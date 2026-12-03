# AI Toolkit (geocine fork)

A fork of [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) that adds the **studio** (a training app), a Go server with a versioned `/v1` API and an MCP server, and GPU-server rental on RunPod, Vast.ai and QuickPod. Everything the fork adds lives in [`ui-go/`](ui-go/); upstream's trainer, models, extensions, database schema and Next.js app (`ui/`) are left unmodified.

## Images and modes

| Image | `AITK_MODE` | What runs | UI | API | MCP | Trains |
|---|---|---|---|---|---|---|
| `ghcr.io/geocine/aitoolkit-studio` (no GPU) | `studio-api` | Go server | studio | `/v1` | ✅ | ❌ rents and manages GPU servers |
| `ghcr.io/geocine/aitoolkit-worker` (GPU) | `worker` (default) | Go server | none (managed through its tunnel) | `/v1` | ❌ | ✅ |
| `ghcr.io/geocine/aitoolkit-worker` (GPU) | `studio` | Go server | studio | `/v1` | ✅ | ✅ |
| `ghcr.io/geocine/aitoolkit-worker` (GPU) | `standalone` | upstream's Next.js app | upstream's UI | upstream's `/api` | ❌ | ✅ (upstream's worker) |

- Each mode starts **one** program: `standalone` never starts the Go server or the studio, and the other modes never start upstream's Next.js app.
- `standalone` is upstream's app as upstream ships it, plus one fix for image and file paths behind proxies ([`ui-go/docker/nextjs-encoded-paths.patch`](ui-go/docker/nextjs-encoded-paths.patch), applied in the image).
- All modes share upstream's database and job folders, so a GPU server switched between modes keeps its jobs and datasets.
- The studio is served at `/studio/`, and `/` goes there.

## Quick start

**Studio API** (no GPU, for example on Dokploy): [`ui-go/docker/compose.studio.yml`](ui-go/docker/compose.studio.yml), with `AI_TOOLKIT_AUTH`, `AITK_PUBLIC_URL` and a provider key. It rents GPU servers and runs them as workers. See [`ui-go/docs/studio-api.md`](ui-go/docs/studio-api.md).

**One GPU server with the studio** (an `amd64` host with an NVIDIA GPU, RTX 30-series / A100 or newer, driver 580+, and the NVIDIA Container Toolkit):

```bash
docker run -d --gpus all -p 8675:8675 \
  -e AITK_MODE=studio \
  -e AI_TOOLKIT_AUTH=<long-random-token> \
  -e HF_TOKEN=<hf-token-for-gated-models> \
  ghcr.io/geocine/aitoolkit-worker:latest
```

Open `http://<host>:8675/studio/`, or use `/v1` (OpenAPI at `/v1/openapi.json`) and `/mcp` with `Authorization: Bearer <token>`. Use `-e AITK_MODE=standalone` instead for upstream's own app.

**From source** (Go 1.26, Node 22; upstream's Python environment to train):

```bash
cd ui && npx prisma db push && cd ..   # once: create aitk_db.db with upstream's schema
cd ui-go/studio && npm ci && npm run build && cd ..
go run . --port 8675                   # studio mode: /studio/, /v1, /mcp and the queue worker
go run . --studio-api                  # or the studio API: no GPU, http://127.0.0.1:8675/studio/
```

## Documentation

- [`ui-go/README.md`](ui-go/README.md): the Go server's layout, flags, rebasing onto upstream and image builds
- [`ui-go/docs/deploy.md`](ui-go/docs/deploy.md): modes, the image, env vars, failover and bootstrapping
- [`ui-go/docs/studio-api.md`](ui-go/docs/studio-api.md): the studio API, locally or in its own image
- [`ui-go/docs/providers.md`](ui-go/docs/providers.md): RunPod, Vast.ai and QuickPod setup and simulate mode
- [`ui-go/docs/headless.md`](ui-go/docs/headless.md): the `/v1` API, events, portable jobs and MCP code mode
- [`ui-go/docs/bundle-format.md`](ui-go/docs/bundle-format.md): the resumable run bundle format

For supported models, Python installation, dataset preparation, config examples and CLI training (`run.py`), see upstream [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit).
