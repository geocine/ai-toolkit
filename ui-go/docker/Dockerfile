# Fork image: upstream's own image plus the Go server.
#
# The base is upstream's docker/Dockerfile built unchanged (see
# ui-go/scripts/build_and_push.sh), so Python, CUDA, torch, Node and the
# Prisma CLI all follow upstream after a rebase with no edits here. This layer
# adds the Go server and the studio, and makes the end of upstream's
# /start.sh start one program by AITK_MODE: upstream's own app for
# standalone (its UI rebuilt with nextjs-encoded-paths.patch), the Go server
# for every other mode (ui-go/docker/start-go.sh).
#
# Build from the repo root:
#   docker build -f ui-go/docker/Dockerfile --build-arg BASE_IMAGE=<upstream image> .

ARG BASE_IMAGE=aitoolkit-upstream:local

FROM golang:1.26 AS go-build
WORKDIR /src
COPY ui-go/go.mod ui-go/go.sum ./
RUN go mod download
COPY ui-go/ ./
ARG GIT_SHA=
RUN CGO_ENABLED=0 go test ./internal/... && \
    CGO_ENABLED=0 go build -trimpath -ldflags="-s -w -X github.com/geocine/aitoolkit/handlers/v1.buildVersion=${GIT_SHA} -X github.com/geocine/aitoolkit/internal/mode.image=gpu" -o /out/aitk-server .

# The studio (ui-go/studio), served at /studio/ so one server URL works from a phone.
FROM node:22-alpine AS studio-build
# the studio compiles upstream's job-editor definitions in (ui-go/studio/upstream):
# ui/src, its help images, and each extension package's ui.tsx (built-in and
# the user's own under extensions/), at their repo paths
WORKDIR /repo/ui-go/studio
COPY ui-go/studio/package.json ui-go/studio/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY ui/src /repo/ui/src
COPY ui/public/imgs /repo/ui/public/imgs
COPY extensions_built_in /repo/extensions_built_in
COPY extensions /repo/extensions
COPY ui-go/studio/ ./
RUN npm run build

FROM ${BASE_IMAGE}

COPY --from=go-build /out/aitk-server /app/ai-toolkit/ui-go/aitk-server
COPY --from=studio-build /repo/ui-go/studio/dist /app/ai-toolkit/ui-go/studio/dist
COPY ui-go/docker/start-go.sh ui-go/docker/nextjs-encoded-paths.patch /tmp/ui-go/
# Generate's Enhance button (POST /v1/scripts): a small model rewrites the prompt
COPY ui-go/docker/enhance_prompt.py /app/ai-toolkit/ui_scripts/enhance_prompt.py
# the stack Merge on the LoRAs page; the base image may carry an older copy
COPY ui_scripts/merge_loras.py /app/ai-toolkit/ui_scripts/merge_loras.py
# kreata, the Rust Krea 2 renderer: Generate's second engine for Krea 2 (the
# inference engine runs it per request; ui-go/docker/kreata/kreata_backend.py).
# ui-go/docker/kreata/build.sh fills bin/; built without it, the image simply
# offers no kreata engine.
COPY ui-go/docker/kreata/bin/ /app/kreata/
COPY ui-go/docker/kreata/kreata_backend.py /app/ai-toolkit/extensions_built_in/inference_engine/kreata_backend.py
COPY ui-go/docker/kreata/patch_engine.py /tmp/ui-go/patch_engine.py
RUN rm -f /app/kreata/.gitkeep && chmod +x /app/kreata/* 2>/dev/null; \
    python /tmp/ui-go/patch_engine.py /app/ai-toolkit/extensions_built_in/inference_engine/engine.py

# Keep upstream's pod setup (ssh, env export). Its final "Starting AI Toolkit
# UI" step moves, unchanged, to /start-upstream-ui.sh, which start-go.sh runs
# only for standalone; every other mode starts the Go server instead. Fail the
# build if upstream changed that step rather than guess. Then patch upstream's
# app for standalone and rebuild it: a patch that no longer applies fails the
# build, one upstream already has is skipped.
RUN sed -i 's/\r$//' /start.sh /tmp/ui-go/start-go.sh && \
    sed -i '/ssh_host_dsa_key/,/^[[:space:]]*fi$/d' /start.sh && \
    if ! grep -q '^echo "Starting AI Toolkit UI' /start.sh; then \
        echo 'upstream docker/start.sh no longer has the "Starting AI Toolkit UI" step; update ui-go/docker/Dockerfile' >&2; \
        exit 1; \
    fi && \
    printf '#!/bin/bash\n' > /start-upstream-ui.sh && \
    sed -n '/^echo "Starting AI Toolkit UI/,$p' /start.sh >> /start-upstream-ui.sh && \
    sed -i '/^echo "Starting AI Toolkit UI/,$d' /start.sh && \
    cat /tmp/ui-go/start-go.sh >> /start.sh && \
    chmod +x /start.sh /start-upstream-ui.sh && \
    cd /app/ai-toolkit && \
    if git apply --check -R /tmp/ui-go/nextjs-encoded-paths.patch 2>/dev/null; then \
        echo 'upstream already has nextjs-encoded-paths.patch: skipped (delete the patch)'; \
    else \
        git apply --verbose /tmp/ui-go/nextjs-encoded-paths.patch && \
        cd /app/ai-toolkit/ui && npm run build; \
    fi && \
    rm -rf /tmp/ui-go

# A worker by default: reached only through its tunnel to the studio API that
# launched it (AITK_STUDIO_API_URL). Set AITK_MODE=studio for the studio and
# trainer on one node you open directly, or standalone for upstream's own app. The studio
# API (no trainer) is its own image: this binary refuses AITK_MODE=studio-api.
ENV AITK_MODE=worker
# fewer out-of-memory failures from fragmentation on large models; a
# template's PYTORCH_CUDA_ALLOC_CONF still wins
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EXPOSE 8675
WORKDIR /
CMD ["/start.sh"]

# What hosts this image runs on, read by the server's image check before a GPU
# server starts it. ui-go/scripts/build_and_push.sh computes every value from
# the base it just built; a plain docker build leaves them empty, which the
# check treats as missing. Kept last so a new value only rebuilds this layer.
ARG AITK_VERSION= AITK_REVISION= AITK_REVISION_SHORT= AITK_CREATED= AITK_UPSTREAM= AITK_BASE_NAME= \
    AITK_FLAVOR= AITK_CUDA= AITK_DRIVER_MIN= AITK_TORCH= AITK_SM= AITK_PTX= AITK_SM_FLASH_ATTN= AITK_BASE_UNPACKED=
LABEL org.opencontainers.image.title="aitoolkit-worker" \
      org.opencontainers.image.version="${AITK_VERSION}" \
      org.opencontainers.image.revision="${AITK_REVISION}" \
      org.opencontainers.image.created="${AITK_CREATED}" \
      org.opencontainers.image.source="https://github.com/geocine/ai-toolkit" \
      org.opencontainers.image.base.name="${AITK_BASE_NAME}" \
      io.github.geocine.aitk.schema="1" \
      io.github.geocine.aitk.server="go" \
      io.github.geocine.aitk.api="1" \
      io.github.geocine.aitk.revision="${AITK_REVISION_SHORT}" \
      io.github.geocine.aitk.upstream="${AITK_UPSTREAM}" \
      io.github.geocine.aitk.flavor="${AITK_FLAVOR}" \
      io.github.geocine.aitk.cuda="${AITK_CUDA}" \
      io.github.geocine.aitk.driver_min="${AITK_DRIVER_MIN}" \
      io.github.geocine.aitk.torch="${AITK_TORCH}" \
      io.github.geocine.aitk.sm="${AITK_SM}" \
      io.github.geocine.aitk.ptx="${AITK_PTX}" \
      io.github.geocine.aitk.sm.flash_attn="${AITK_SM_FLASH_ATTN}" \
      io.github.geocine.aitk.platform="linux/amd64" \
      io.github.geocine.aitk.port="8675" \
      io.github.geocine.aitk.health="/v1/health" \
      io.github.geocine.aitk.size.base_unpacked="${AITK_BASE_UNPACKED}"
