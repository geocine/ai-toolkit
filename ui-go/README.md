# ai-toolkit Go server

The fork's server: the `/v1` API, `/mcp`, the studio (`studio/`, served at
`/studio/`) and a job queue worker in place of upstream's (`ui/cron`), working
against upstream's database, job folders and Python entry point (`run.py`).
It does not serve upstream's `/api`: standalone mode runs upstream's own
Next.js app for that (docs/deploy.md, Modes).

## How this fork stays rebase-friendly

Everything the fork adds lives under `ui-go/`. No upstream file is modified,
so rebasing onto upstream never conflicts and every Python-side change
(models, trainers, extensions) arrives untouched. The one change to upstream's
app, the encoded-path fix standalone runs with, is a patch the image applies
(`docker/nextjs-encoded-paths.patch`), not an edit to `ui/`.

The Go side depends on upstream only through these contracts, and each one is
checked automatically:

| Upstream contract | Where it lives | How drift is caught |
|---|---|---|
| Database schema | `ui/prisma/schema.prisma` | `go test ./parity/` (`TestSchemaDrift`), plus a schema check at startup |
| Job editor | `ui/src/app/jobs/new/*` (compiled into the studio) | `go test ./parity/` (`TestEditor*`) |
| Job launch | `ui/cron/actions/startJob.ts`, `run.py`, `.job_config.json` | a real job |
| Docker image | `docker/Dockerfile`, `docker/start.sh` | the fork image is built *on top of* upstream's; the build fails if `start.sh` changes shape or the Next.js patch no longer applies |

The schema is owned by upstream: the Go server never creates or alters tables.
Create or migrate the database with upstream's Prisma CLI (`npx prisma db push`
in `ui/`); the Docker image does this on start. The studio API is the one
exception: it creates its own from an embedded copy of the schema, kept equal
to upstream's by `go test ./parity/`.

## Rebasing onto upstream

```bash
git fetch upstream            # or update the local main that mirrors it
git rebase main               # from the go-react branch; no conflicts expected
cd ui-go
go build ./... && go vet ./...
go generate ./internal/hostfit # refresh the built-in model list (studio's "What will you train?")
go test ./...                 # schema drift and job-editor parity fail on anything new upstream
git apply --check docker/nextjs-encoded-paths.patch --directory=.. # still applies to upstream's ui/?
```

`go test ./cmd/modelsgen` fails while the built-in model list differs from
upstream's; `go generate ./internal/hostfit` rewrites it. A new model has no
VRAM data until it gets a row in `internal/hostfit/vram.go`.

When `go test ./parity/` fails, it names the column or editor field to port.

## Layout

```
main.go                 flags, startup, the studio at /studio/
internal/server         route table (every handler package)
internal/store          SQLite access in Prisma's storage format (DateTime = ms, Boolean = 0/1)
internal/worker         queue loop and job launch (detached; Windows uses a relay like upstream)
internal/settings       cached settings (DATASETS_FOLDER, TRAINING_FOLDER, ...)
internal/httpx          JSON helpers, route registry, auth middleware
internal/{paths,safepath,proc,apicache,engines,jsonx}
handlers/v1*            the /v1 API; handlers/{media,inference,datasets,system} the few routes ported from upstream's API
studio/                 the studio (Vite + React), built to studio/dist
parity/                 drift tests against upstream's files
docker/                 image layer over upstream's image (start-go.sh, the Next.js patch); compose files
scripts/                build_and_push.sh (offline tests in scripts/testdata/), release.sh, failover_test.py
```

## Running locally

```bash
cd ui && npx prisma db push && cd ..   # once: create/migrate aitk_db.db with upstream's schema
cd ui-go
(cd studio && npm ci && npm run build) # studio -> studio/dist, served at /studio/
go run . --port 8675                   # /v1, /mcp and the studio on :8675, queue worker included
```

That is `AITK_MODE=studio`, the binary's default. `AITK_MODE=worker` is a GPU
server managed by a studio API through its tunnel (docs/deploy.md, Modes).
`standalone` is upstream's own app, which only the image starts.

No GPU or checkout? `go run . --studio-api` runs the studio API, which only
creates and tracks GPU servers, with its own databases and the studio at
`/studio/`: see [docs/studio-api.md](docs/studio-api.md).

For studio work, run `npm run dev` in `studio/` (studio/README.md).

Flags: `--port` (env `PORT`, default 8675), `--host`, `--no-worker` (when
upstream's worker is running instead; run only one worker per database).

Env, same as upstream: `AI_TOOLKIT_AUTH` (bearer token for `/v1` and `/mcp`;
media reads stay public), `MODELS_PATH`, `AI_TOOLKIT_DB_JOURNAL_MODE`, plus
`AI_TOOLKIT_ROOT` to point at a checkout other than `..`.

## Docker

Production is one image configured by env vars (no compose): see
[docs/deploy.md](docs/deploy.md) for the variables, provider setup and how a
job continues on another provider. To rent a GPU server on RunPod, Vast.ai
or QuickPod from the studio, or set one up by hand, see
[docs/providers.md](docs/providers.md).

```bash
ui-go/scripts/build_and_push.sh            # base: upstream's docker/Dockerfile at the merge-base; then the Go layer
ui-go/scripts/build_and_push.sh --push     # push <sha>, <timestamp>, <version>, cu130, latest; verify <sha>
ui-go/scripts/build_and_push.sh --verify   # re-check the pushed <sha> (after making the package public)
python ui-go/scripts/failover_test.py      # local failover test (docker/compose.local.yml, GPU)
```

The image is the public package `ghcr.io/geocine/aitoolkit-worker` (linux/amd64,
CUDA 13.0, driver 580 or newer, RTX 30-series or A100 and newer). Its tags,
labels and host requirements, and how to publish it the first time, are in
[docs/deploy.md](docs/deploy.md#the-image). `IMAGE` (default
`ghcr.io/geocine/aitoolkit-worker`), `UPSTREAM_REF` (default `main`),
`REBUILD_BASE=1`, `BASE_INSTALLER=uv` and `ALLOW_RETAG=1` adjust the build.

## Headless API

[docs/headless.md](docs/headless.md) is the contract for apps and agents:
the `/v1` API, events, recovery and resume, portable jobs, remotes and MCP
code mode.
