# Deploying

Production is **one image**, configured only through environment variables:
`ghcr.io/geocine/aitoolkit-worker`. It contains upstream's whole toolkit (Python,
CUDA, torch, extensions, its Next.js app) and the Go server on port **8675**
(`/v1`, `/mcp`, events, the studio) with its job worker. `AITK_MODE` starts one
of them, never both. Nothing else needs to run beside it: no compose, no
database server, no sidecar.

A GPU server is treated as disposable. With a remote configured, every
running job keeps its resumable state there, and the same image started on
another provider picks the job up and continues from the last checkpoint.

## Modes

`AITK_MODE` decides what a server is. The image defaults to `worker`.

| `AITK_MODE` | Runs | Agents talk to | Listens on |
|---|---|---|---|
| `worker` (image default) | The Go server and trainer only: no studio or `/mcp`. It dials `AITK_STUDIO_API_URL` and is managed from there. Every server the studio creates is one. | The studio API's `/mcp` | `127.0.0.1` only: reached through its tunnel |
| `studio` (binary default) | The Go server: the studio at `/studio/`, `/v1`, `/mcp` and the trainer on one node. | This server's `/mcp` | `0.0.0.0:8675` |
| `standalone` | Upstream's own app instead of the Go server: its Next.js UI, its `/api` and its job worker, with one fix (`ui-go/docker/nextjs-encoded-paths.patch`). No studio, `/v1` or `/mcp`, and none of the env below except upstream's own (`AI_TOOLKIT_AUTH`, `HF_TOKEN`). | — | `0.0.0.0:8675` |

The studio without a trainer is its own image, `ghcr.io/geocine/aitoolkit-studio`
(docs/studio-api.md): this image refuses `AITK_MODE=studio-api`. A server you
start by hand needs `AITK_MODE=studio` (or `standalone`). A `worker` without
`AITK_STUDIO_API_URL` refuses to start, and says so. Worker and studio share
upstream's database and job folders with standalone, so a server switched
between them keeps its jobs and datasets.

## Quick start

```bash
docker run -d --gpus all -p 8675:8675 \
  -e AITK_MODE=studio \
  -e AI_TOOLKIT_AUTH=<long random token> \
  -e AITK_S3_ENDPOINT=https://<account>.r2.cloudflarestorage.com \
  -e AITK_S3_BUCKET=<bucket> \
  -e AITK_S3_ACCESS_KEY_ID=<key id> -e AITK_S3_SECRET_ACCESS_KEY=<secret> \
  -e AITK_SYNC_REMOTE=s3 -e AITK_AUTO_RESUME=1 -e AITK_IMPORT_ON_BOOT=all \
  -e HF_TOKEN=<hf token, for gated base models> \
  ghcr.io/geocine/aitoolkit-worker:latest
```

Then open the studio at `http://<host>:8675/studio/` (`/` goes there), or
point a client at the `/v1` API (`/v1/openapi.json`) or MCP at `/mcp` with
`Authorization: Bearer <token>`. The studio installs on a phone home screen:
open it there and choose "Add to Home Screen".

## Providers

The container needs a GPU, port 8675 exposed over HTTP, and the env vars.

| Provider | How |
|---|---|
| RunPod | Template: container image above, *Expose HTTP Ports* `8675`, env vars in the template (with `AITK_MODE=studio`). Reach it at `https://<pod id>-8675.proxy.runpod.net`. `PUBLIC_KEY` enables SSH (upstream's start script). Stop and terminate go through RunPod's API v2. |
| Vast.ai | Image above; *Docker options* `-p 8675:8675 -e AITK_MODE=studio -e ...`. Use the mapped port shown on the instance. |
| QuickPod | Template: *Docker Image Path* above, *Docker Options* `-p 8675:8675 -e AITK_MODE=studio -e AI_TOOLKIT_AUTH=... -e ...`. Use the URL under *Connect*, *Exposed Ports*. |
| Lambda, any VM | `docker run` as in the quick start (NVIDIA Container Toolkit installed). |

Or create one from the studio: docs/providers.md (step-by-step template
guides for all three are there too).

No server yet? Run the studio API on your laptop, a VPS or in Docker:
docs/studio-api.md.

Disks can be ephemeral: training state lives on the remote. Mount
`/root/.cache/huggingface` only to keep base models across restarts on the
same machine.

## The image

`ghcr.io/geocine/aitoolkit-worker` is a **public** GHCR package, so hosts pull it
without a login. There is one flavor, `cu130`: linux/amd64 only, on
`nvidia/cuda:13.0.3-runtime-ubuntu24.04` with torch `2.13.0+cu130`, about
6.5 GB to download and 13.7 GB unpacked.

While the package is missing or private, the studio says "The server image
ghcr.io/geocine/aitoolkit-worker isn't published yet, or it's still private." and
GPU servers cannot start it. Offers and the suggested GPU still work: hosts
are judged against the image's built-in requirements (the ones below).

**Tags**
| Tag | Moves | Use |
|---|---|---|
| `:<sha>` | never | One build: the short commit (`git rev-parse --short HEAD`), the same value as `version` in `/v1/health`. GPU servers created from the studio run this tag. |
| `:latest` | every build | The newest build. Fine for `docker run`. A launch from the studio resolves it to its `:<sha>` first, because RunPod caches `:latest`. |
| `:cu130` | every build | The newest build of the cu130 flavor: the same as `latest` today, and the slot a second flavor would sit beside. |
| `:<version>` (`0.13.34`) | every build | Upstream's `version.py`, as a friendly name. Every fork build on that version overwrites it. |
| `:<yymmddHHMM>` | never | The build time, kept for older scripts. |

A hand-made template can pin `:<sha>` to stay on one build. A `:<sha>` is
never moved: `build_and_push.sh --push` refuses to push one that already
exists with a different image unless `ALLOW_RETAG=1`.

**Labels.** The Go layer says what hosts the image runs on. Every value is
read from the freshly built base, never typed by hand. The image check reads
the labels first. An image without them (an older tag, `ostris/aitoolkit`,
your own build) is judged from its `NVIDIA_REQUIRE_CUDA` env and a built-in
table instead.
| Label (`io.github.geocine.aitk.`) | Example | Meaning |
|---|---|---|
| `server` | `go` | Runs the Go server the studio talks to: only such an image can be launched from the studio. |
| `api` | `1` | The `/v1` major version. Another value is a warning. |
| `revision`, `upstream` | `f53a407`, `c22f21fa958a` | The build (its `:<sha>` tag) and the upstream commit of the base. |
| `flavor`, `torch` | `cu130`, `2.13.0+cu130` | torch's CUDA build. |
| `cuda` | `13.0` | The CUDA floor, from the base's `NVIDIA_REQUIRE_CUDA`. Hosts are gated on this. |
| `driver_min` | `580` | The driver branch for that CUDA, for display. |
| `sm`, `ptx` | `75,80,86,90,100,120`, empty | GPU architectures torch has kernels (and PTX) for. |
| `sm.flash_attn` | `80,90,100,120` | The architectures flash-attn has kernels for. |
| `platform`, `port`, `health` | `linux/amd64`, `8675`, `/v1/health` | |
| `size.base_unpacked` | `13689223168` | The base's unpacked bytes, for the disk need. |
| `schema` | `1` | Bumped when a label changes meaning. |

The standard `org.opencontainers.image.*` labels are set too: `title`,
`version` (upstream's version, replacing Ubuntu's `24.04` inherited from the
base), `revision` (the full commit), `created` (the commit time in UTC),
`source` (links the package to `github.com/geocine/ai-toolkit`) and
`base.name`. Read them with
`docker image inspect -f '{{json .Config.Labels}}' ghcr.io/geocine/aitoolkit-worker:<sha>`,
or without pulling with `aitk-server image-check` (below).

**Host requirements** (the cu130 build). The server checks these before it
rents a host and again at launch (docs/headless.md, "Images and hosts").
| | Needs | Otherwise |
|---|---|---|
| CPU | amd64 | arm64 hosts (GH200, GB10) are blocked. |
| GPU vendor | NVIDIA | AMD (MI300X) is blocked: there is no ROCm build. |
| GPU | sm_80 or newer: A100, A30, RTX 30-series, RTX A2000-A6000, A10, A40, RTX 40-series, L4, L40, L40S, RTX Ada cards, H100, H200, B200, B300, RTX 50-series, RTX PRO Blackwell | sm_75 (T4, RTX 20-series, GTX 16-series) runs torch but not flash attention and has no native bf16: hidden from offers, a warning when shown. sm_70 and older (V100, Titan V, P100, GTX 10-series) have no kernels and are blocked. The B300 runs the sm_100 kernels and is not yet tested. |
| Driver | CUDA 13.0 or newer: driver branch 580 or newer | Blocked on every GPU, data-center cards too: the image ships CUDA's forward-compatibility libraries, but they are not verified with it. A driver that cannot be read is a warning. For servers the studio creates on RunPod, RunPod itself places the pod on a CUDA 13.0 host; a template set up by hand needs the CUDA version filter (docs/providers.md). |
| Disk | 22 GB just for the image (6.5 GB download + 13.7 GB unpacked + 2 GB) | Blocked below that. The disk a launch asks for is (image + model + 15 GB for checkpoints and caches) × 1.1, rounded up to 10 GB, at least 40 GB, and 100 GB when the model is not known (FLUX.1-dev: 80 GB). Less is a warning. |
| Download | nothing | The pull time is estimated from the host's reported speed: about 3 minutes at 1376 Mbps, 25 at 73 Mbps. Over 10 minutes is a warning. |

After a launch, what a pre-check cannot see is checked on the machine: a
pull far slower than predicted (3× the estimate, at least 15 minutes) is
`pull_slow`; a failed pull is classified from the provider's text (tag
missing, private, wrong platform, disk full, driver too old) as
`image_pull_failed`; a ready server whose `version` is not the build asked
for gets a warning (the host had an older copy cached); and the server's
CUDA self-check runs one tiny kernel on every GPU (`cuda_failed` when it
cannot).

### Building and publishing

```bash
ui-go/scripts/build_and_push.sh            # upstream's base, then the Go layer with its labels
ui-go/scripts/build_and_push.sh --push     # push <sha>, <timestamp>, <version>, cu130, latest; then verify <sha>
ui-go/scripts/build_and_push.sh --verify   # verify the pushed <sha> of HEAD again, without building
bash ui-go/scripts/testdata/build_and_push_test.sh   # the script's own tests: fake docker, offline
```

Both builds are linux/amd64. The script probes the base once (torch, its
CUDA and kernel targets, flash-attn) and fails when the base does not look
as the labels expect: no CUDA build of torch, no kernel list, or a CUDA or
flash-attn version it has no table entry for. `IMAGE`, `UPSTREAM_REF`,
`REBUILD_BASE=1`, `BASE_INSTALLER=uv` and `ALLOW_RETAG=1` adjust it (header
of the script).

Publishing the first time:
1. Log in to GHCR with a classic personal access token that has the
   `write:packages` scope:
   `echo "$GHCR_TOKEN" | docker login ghcr.io -u geocine --password-stdin`.
   Without it the push itself fails with "unauthorized" or "denied" after the
   build, before any package exists, so there is no settings page yet.
2. On an amd64 machine with Docker (and buildx, for the `:<sha>` guard), run
   `build_and_push.sh --push`. GHCR creates the package **private**, so the
   verify step fails with "denied" and the settings URL.
3. Open `https://github.com/users/geocine/packages/container/aitoolkit-worker/settings`
   and set the visibility to Public.
4. Run `build_and_push.sh --verify`. It runs `image-check --require-go`
   inside the pushed image and must exit 0.

Push again whenever the server changes. A GPU server created from the
studio runs the build of the server that created it when that `:<sha>` is
published, and the newest build otherwise (it then says so).

### Checking an image

```bash
aitk-server image-check [--require-go] [--platform linux/amd64] [--host-json host.json] [--json] <image>
docker run --rm --entrypoint /app/ai-toolkit/ui-go/aitk-server ghcr.io/geocine/aitoolkit-worker:<sha> \
  image-check --require-go ghcr.io/geocine/aitoolkit-worker:<sha>
```

It reads the image's manifest, config and labels from the registry (an
anonymous pull, no layers downloaded) and prints what the image needs and
every check. `--host-json` also checks it against a host (`HostFacts`,
docs/headless.md), `--require-go` blocks when the `sm` label is missing, and
`go run . image-check ...` works from `ui-go/`. Exit 0 when nothing blocks,
1 on a block or an error, 2 when anonymous pulls are denied (private or
missing). Only GHCR and Docker Hub are read; other registries are never
contacted.

## Environment

**Access**
| Variable | Meaning |
|---|---|
| `AI_TOOLKIT_AUTH` | Bearer token for `/api`, `/v1` and `/mcp` (admin). Named, revocable keys can be added with `POST /v1/keys`. Without a token and without keys the server is open. |
| `AITK_VAULT_KEY` | The vault's root key (32 random bytes in base64, or a passphrase of 32+ characters). Secrets are sealed with it instead of with `vault.key` beside the database; setting it moves them onto it and deletes the file. Keep a copy: without it they can't be read. In Dokploy it must also be listed in the compose file's `environment` (it is in `compose.studio.yml`). |
| `HF_TOKEN` | Hugging Face token passed to trainers (gated base models) and the default for `hf` remotes. |
| `AITK_CORS_ORIGINS` | Origins allowed to call the API from a browser app hosted elsewhere (the studio, a desktop webview): comma list, or `*`. Unset = same origin only. A server with no token and no API key also refuses writes (POST, PUT, PATCH, DELETE) from pages on other origins not listed here, so a website you visit cannot drive it. |

**Remotes** (created or updated on every start)
| Variable | Meaning |
|---|---|
| `AITK_S3_ENDPOINT`, `AITK_S3_BUCKET`, `AITK_S3_ACCESS_KEY_ID`, `AITK_S3_SECRET_ACCESS_KEY` | An S3-compatible remote (Cloudflare R2, AWS S3, MinIO, Backblaze B2, ...). |
| `AITK_S3_REGION` (empty: `auto` for R2, else the bucket's own), `AITK_S3_PREFIX`, `AITK_S3_PATH_STYLE` (`1` for MinIO), `AITK_S3_NAME` (`s3`) | Its options and the name it gets. |
| Hugging Face storage bucket | An `s3` remote whose endpoint is `https://<namespace>.s3.hf.co`, with S3 keys (`HFAK…`) generated from a Hugging Face token: `AITK_S3_ENDPOINT=https://<namespace>.s3.hf.co`, `AITK_S3_BUCKET=<bucket>`. Path-style addressing, region `us-east-1` and 256 MB upload parts are set automatically. Unlike a repo, a bucket keeps no history, so a deleted checkpoint frees its space. |
| MEGA S4 | An `s3` remote whose endpoint is one of MEGA's regional endpoints, `https://s3.<region>.megas4.com` (such as `https://s3.eu-amsterdam-1.megas4.com`; the list is in your MEGA S4 settings), with an access key from Object storage → Keys. Any endpoint reaches any bucket, so pick the one closest to your GPU servers. Path-style addressing and the region (taken from the endpoint) are set automatically. |
| `AITK_HF_REPO`, `AITK_HF_REPO_TYPE` (`model`), `AITK_HF_PATH`, `AITK_HF_TOKEN` (else `HF_TOKEN`), `AITK_HF_NAME` (`hf`) | A private Hugging Face repo remote (created if missing). |
| `AITK_REMOTES` | Any number of remotes as JSON: `[{"name","kind":"s3"\|"hf"\|"fs","config":{...},"credentials":{...}}]` (shapes in docs/headless.md). |

**Job defaults** (apply to jobs created without a policy, from any API)
| Variable | Meaning |
|---|---|
| `AITK_SYNC_REMOTE` | Remote that keeps jobs portable (checkpoint + optimizer state + dataset + manifest). |
| `AITK_SYNC_KEEP_OPTIMIZER` (`0`) | `1` keeps `optimizer.pt` on the sync remote after a run completes, so it can be extended later. Default: it is deleted, since a finished LoRA does not need it. A job's `policy.keep_optimizer` overrides it. |
| `AITK_SYNC_KEEP_CHECKPOINTS` | Older checkpoints the sync remote keeps besides the newest: a number, or `all` (default: only the newest). A job's `policy.keep_checkpoints` overrides it. Keep them if you pick the best step after training, since a destroyed pod takes its local copies with it. |
| `AITK_AUTO_UPLOAD_REMOTE` | Remote every new checkpoint is also uploaded to (e.g. a Hugging Face repo for the LoRAs). |
| `AITK_AUTO_RESUME` (`0`) / `AITK_MAX_AUTO_RESUMES` (`3`) | Re-queue a job whose trainer died without finishing, up to N times in a row. |

**Failover**
| Variable | Meaning |
|---|---|
| `AITK_IMPORT_ON_BOOT` | `all` (every job on the remote that was cut off mid-run: queued, running or interrupted; not ones that completed, failed or that you stopped) or a comma list of job names to import and start at boot. |
| `AITK_IMPORT_REMOTE` | Remote to import from (default `AITK_SYNC_REMOTE`). |
| `AITK_IMPORT_WAIT` (`15m`) | How long to keep waiting for another server's lease to expire. |
| `AITK_IMPORT_FORCE` (`0`) | Take jobs over even while another server's lease is valid (only when you know it is gone). |

**Bootstrap from run bundles** (docs/bundle-format.md; see "Bootstrapping a fresh server" below)
| Variable | Meaning |
|---|---|
| `AITK_BOOTSTRAP` | Comma list of run bundles to import once at boot: an `http(s)://` URL (e.g. a signed `/v1/jobs/{id}/bundle` link from another server, a presigned S3 URL), `<remote>:<key>` of a configured remote (`s3:bundles/my_lora_step2000.zip`), or a path inside the container (`/workspace/run.zip`). |
| `AITK_BOOTSTRAP_START` (`1`) | Queue each imported job so training continues from its newest save; `0` only imports. |
| `AITK_BOOTSTRAP_PREFETCH` (`1`) | While a bundle downloads, fetch its base model (`model.name_or_path`, when it is a Hugging Face diffusers repo) into the HF cache with `HF_TOKEN`; the job starts when both are ready. |

**Unattended runs** (docs/headless.md, "Unattended runs"; all changeable at runtime via `/v1/notify` and `/v1/lifecycle`)
| Variable | Meaning |
|---|---|
| `AITK_NOTIFY` | Comma list of notification sinks: `https://ntfy.sh/<topic>` (self-hosted: `ntfy+https://<host>/<topic>`), a Discord webhook URL, `telegram://<bot token>@<chat id>`, `pushover://<api token>@<user key>`, any other `https://` URL (JSON webhook). |
| `AITK_NOTIFY_EVENTS` (all) | Kinds to send: `started,resumed,sample,checkpoint,completed,failed,interrupted,lease_lost,sync_failed,lifecycle,stalled`. |
| `AITK_NOTIFY_SAMPLE_EVERY` (`15m`) | At most one sample grid per job this often. |
| `AITK_PUBLIC_URL` | This server's public URL, for tap-through links (default: RunPod's proxy URL or Vast.ai's mapped port when detected) and for signed download links (`POST /v1/links`; default: the URL the client called). |
| `AITK_GITHUB_CLIENT_ID`, `AITK_GITHUB_CLIENT_SECRET`, `AITK_GITHUB_USERS` | GitHub sign-in for the studio (studio and studio-api modes): an OAuth App with callback `<origin>/v1/auth/github/callback`, and the GitHub names allowed to sign in. Without them the studio signs in with the token. See `docs/studio-api.md`, "Signing in". |
| `AITK_STUDIO_MULTI_SERVER` | `1` shows the studio's Servers page (add servers by URL and token). Off by default: the studio served by a server works with that server and the GPU servers it creates. |
| `AITK_ALLOWED_IPS` | Addresses or CIDR ranges, comma separated (`203.0.113.7, 198.51.100.0/24`). When set, every other address gets 403 on every route: the studio, `/v1`, `/api` and `/mcp`. Still open to any address: this machine, `GET /v1/health`, GPU servers' tunnel (its handshake is the credential) and signed links. A value it cannot read refuses everything. The MCP page shows the list and the address your browser comes from. |
| `AITK_CLIENT_IP_HEADER` | Header holding the client's address when the server sits behind a proxy on a private address that sets it, e.g. `CF-Connecting-IP` behind Cloudflare. Without it, the address is the last public `X-Forwarded-For` hop (Dokploy's Traefik sets it). |
| `AITK_STUDIO_URL` | Where links open the studio (default `<public url>/studio/` when the image serves it). |
| `AITK_WHEN_DONE` (`keep`) | `stop` or `destroy` this server once every queue is idle and the last job reached the trigger, after verifying the finished jobs' results are on a remote (never when they are only here). |
| `AITK_WHEN_DONE_DELAY` (`10m`) | Countdown before acting; cancel, extend or skip it from the studio, the API or MCP. A job queued meanwhile cancels it; only training runs arm it (not caption jobs or inference engines), and it waits for bundle transfers and uploads in flight. |
| `AITK_WHEN_DONE_ON` (`completed`) | `any` also triggers when the last job failed. |
| `AITK_WHEN_DONE_BUNDLE` | A remote to keep each finished run in as a resumable bundle (`bundles/<name>_step<step>.zip`, docs/bundle-format.md) before acting. Pushed when missing, verified by size, and preferred over the sync and upload checks. It holds the newest checkpoint, or every one when the job keeps older checkpoints (`keep_checkpoints`); `AITK_WHEN_DONE_BUNDLE_CHECKPOINTS=all|latest` forces either. |
| `AITK_WHEN_DONE_LIMIT` (off) | Time limit in hours (`10`) or a duration (`90m`): act at that time whatever runs, warned 10 min ahead. A destroy becomes a stop while a run is going or results are only on the server. `AITK_WHEN_DONE_LIMIT_ACTION`: `stop` (default) or `destroy`. |
| `AITK_WHEN_DONE_IDLE` (off) | Minutes with no run, no transfer and every GPU under `AITK_WHEN_DONE_IDLE_GPU` percent (default 5), then the countdown and results check. `AITK_WHEN_DONE_IDLE_ACTION`: `stop` (default) or `destroy`. |
| `AITK_WHEN_DONE_STALL` (off) | Minutes a run may stay on one step before it is reported (`stalled`); `AITK_WHEN_DONE_STALL_STOP=1` also stops it. |
| `AITK_WHEN_DONE_DRY_RUN` (`0`) | Log and emit events instead of calling the provider. |
| `AITK_WHEN_DONE_PROVIDER` (auto) | `runpod`, `vast`, `quickpod`, `command` or `exit`. Auto: `AITK_WHEN_DONE_CMD`, else RunPod (`RUNPOD_POD_ID`), else Vast.ai (`CONTAINER_ID` + `CONTAINER_API_KEY`), else QuickPod (`CONTAINER_LABEL` + `QUICKPOD_PORT_8675` + `AITK_QUICKPOD_API_KEY`), else the process exits. |
| `AITK_RUNPOD_API_KEY` | A full RunPod key (the pod's own `RUNPOD_API_KEY` may only be allowed to stop, not terminate; then the pod is stopped and its disk still billed). |
| `AITK_VAST_API_KEY` | Overrides Vast.ai's per-instance `CONTAINER_API_KEY`. |
| `AITK_QUICKPOD_API_KEY` | A QuickPod key with `pods:write`: QuickPod gives a pod no key of its own, so without it the pod cannot stop or destroy itself. |
| `AITK_WHEN_DONE_CMD` | Shell command that ends the server instead (gets `AITK_WHEN_DONE_ACTION=stop\|destroy`). |

**Provisioning** (creating GPU servers from this server; docs/providers.md)
| Variable | Meaning |
|---|---|
| `AITK_PROVISION_RUNPOD_KEY`, `AITK_PROVISION_VAST_KEY`, `AITK_PROVISION_QUICKPOD_KEY` | Provider keys used when none was saved through the API. Never the self-terminate keys above, so a GPU server does not become a launcher. |
| `AITK_PROVISION_PROVIDERS` (all) | Comma list of providers to offer (`runpod,vast,quickpod`). |
| `AITK_PROVISION_MAX_RUNNING` (`2`) | Live machines per provider, 1 to 20, unless set per provider through the API. |
| `AITK_PROVISION_READY_TIMEOUT` (`20m`) | When a machine that never answered is marked failed. It is not terminated and still bills. |
| `AITK_PROVISION_SIMULATE` (`0`) | `1` answers every provider from in-process mocks: no credits, no provider calls. Local testing only. |
| `AITK_PROVISION_SIMULATE_DELAY` (`15s`) | How long a simulated machine takes to come up. |
| `AITK_PROVISION_SIMULATE_REGISTRY` (unset) | `real` keeps simulate's mock providers but checks images against the real public registries and sizes models from Hugging Face (anonymous reads), instead of the in-process mocks. |
| `AITK_IMAGECHECK_ALLOW_LOOPBACK_PROXY` (`0`) | `1` lets the image check go through an `HTTPS_PROXY` or `HTTP_PROXY` on this machine. It otherwise dials public addresses only. |

**Studio API** (no GPU or trainer; creates and tracks GPU servers; docs/studio-api.md)
| Variable | Meaning |
|---|---|
| `AITK_MODE` (image: `worker`; binary: `studio`) | `worker`, `studio` or `standalone` (see Modes; the binary refuses `standalone`, which only the image starts). The studio API image sets `studio-api` itself; this image refuses it. |
| `AITK_STUDIO_API_URL` | `worker` only: the studio API this worker dials its tunnel to. https, or plain http only to localhost, `host.docker.internal` or a private address. The studio sets it, with `AITK_MACHINE_ID` and `AI_TOOLKIT_AUTH`, on every server it creates. |
| `AITK_STUDIO_API` (`0`) | The older switch for studio API mode, which only the studio API image and a source build accept: `1`, `true` or `yes` runs this server as the studio API (same as `--studio-api`): its own databases, no trainer, and `127.0.0.1` unless `--host` is given. A reachable address needs `AI_TOOLKIT_AUTH`. |
| `AITK_STUDIO_API_DIR` | Where the studio API keeps its databases (same as `--data-dir`; default `<user config dir>/aitk-studio-api`). |
| `AITK_ALLOWED_HOSTS` | Extra `Host` names an open studio API (no token, no API key) answers besides `127.0.0.1`, `[::1]`, `localhost` and the host of `AITK_PUBLIC_URL`: comma list of `host` or `host:port`. |

**Server** (rarely needed)
`PORT` (8675), `MODELS_PATH`,
`AI_TOOLKIT_DB_JOURNAL_MODE`, `AI_TOOLKIT_EVENT_RETENTION` (`336h`),
`AI_TOOLKIT_GO_DB`, `AI_TOOLKIT_ROOT`, `AITK_STUDIO_DIR` (studio build served at
`/studio/`, default `ui-go/studio/dist`).

## How failover works

1. A job with a sync remote pushes its dataset once (content addressed),
   then after every checkpoint the newest checkpoint and `optimizer.pt`, the
   loss log, log and config, and finally a manifest that names them. It holds
   a lease in that manifest, renewed every minute, valid for five.
2. The server goes away. Nothing is lost beyond the steps since the last
   checkpoint (`save.save_every` sets that window).
3. The image starts somewhere else with the same env. With
   `AITK_IMPORT_ON_BOOT`, it waits for the old lease to expire (at most five
   minutes), downloads and verifies (sha256) the state, recreates the job and
   starts it; ai-toolkit continues from the checkpoint. Without it, a client
   calls `POST /v1/portable/import` (or `aitk.portable.import` over MCP).
4. If the old server comes back, it sees it lost the lease and stops its copy.

## Bootstrapping a fresh server

The slow part of a new GPU server is getting the run onto it. A run bundle
(docs/bundle-format.md) carries everything: dataset with its latent and
text-embedding caches, the newest save, `optimizer.pt`, config. One
`docker run` turns an empty machine into the run, continuing:

```bash
docker run -d --gpus all -p 8675:8675 \
  -e AI_TOOLKIT_AUTH=<token> -e HF_TOKEN=<hf token> \
  -e AITK_S3_ENDPOINT=... -e AITK_S3_BUCKET=... -e AITK_S3_ACCESS_KEY_ID=... -e AITK_S3_SECRET_ACCESS_KEY=... \
  -e AITK_BOOTSTRAP=s3:bundles/my_lora_step2000.zip \
  ghcr.io/geocine/aitoolkit-worker:latest
```

At boot, for each ref in `AITK_BOOTSTRAP`, in order:
1. If this ref was imported before and its job still exists, it is skipped
   (restarts never import twice). The bundle's job name and step are read
   up front when possible (a library item's `.json` summary, one ranged GET
   of a URL's first MiB, a local file); a job of that name at the same or a
   later step is skipped, an older one is left alone with a log line.
2. Its base model starts downloading into the HF cache in parallel
   (`AITK_BOOTSTRAP_PREFETCH`, below), the bundle is downloaded and imported
   like `POST /v1/bundles/imports` (task visible at `GET /v1/bundles/imports`,
   `bundle.import` events, `ref` set).
3. With `AITK_BOOTSTRAP_START=1` (default) the job is queued once the
   prefetch finished: ai-toolkit picks up the newest save and `optimizer.pt`.

A failed import is logged (`bootstrap <ref>: attempt n failed: ...`) and
retried after 30 s, 2 min and 8 min when the cause can pass (network, remote,
a URL not there yet); a bundle that is invalid or conflicts with a job or
dataset here is not retried.

Make bundles with `POST /v1/jobs/{id}/bundle/push {remote}` (library at
`bundles/` on the remote) or download one (`GET /v1/jobs/{id}/bundle`, or a
signed link from `POST /v1/links` that the new server can fetch without a
token). A hand-made zip of `data/` + `output/<name>/` works too.

Prefetch: when `model.name_or_path` is a Hugging Face repo id with a
`model_index.json` (diffusers format), the server runs
`DiffusionPipeline.download(repo)` with the toolkit's Python and `HF_TOKEN`:
model_index.json and the component folders only, not single-file
checkpoints next to them. Other repos, local paths and the extra repos some
archs load (e.g. accuracy-recovery adapters for quantized models) are left
to the trainer; a failed prefetch only adds a warning to the task and the
trainer downloads instead.

## Local testing

`ui-go/docker/compose.local.yml` stands up MinIO as R2 and two servers as two
providers on one machine, and `ui-go/scripts/failover_test.py` runs a real
SD 1.5 job through it: train on node-a, remove node-a mid-training, watch
node-b pick the job up from the env alone and finish it.

```bash
ui-go/scripts/build_and_push.sh            # build the image locally
python ui-go/scripts/failover_test.py      # ~10 minutes, GPU required
```
