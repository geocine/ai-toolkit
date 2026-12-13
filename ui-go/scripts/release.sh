#!/usr/bin/env bash
# Publish HEAD: the worker image, then the studio image at the same sha (the
# studio launches workers at its own build tag), and only then the branch.
# Dokploy deploys on a push to the branch, so pushing the code last means its
# automatic deploy already finds the new :latest (one deploy, not two).
#
#   ui-go/scripts/release.sh            # images, then git push
#   ui-go/scripts/release.sh --no-git   # images only
set -euo pipefail
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
cd "$(git rev-parse --show-toplevel)"

GIT=true
for arg in "$@"; do
  case "$arg" in
    --no-git) GIT=false ;;
    *) echo "release.sh: unknown argument $arg" >&2; exit 2 ;;
  esac
done
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "release.sh: commit your changes first (the images are tagged with HEAD)" >&2
  exit 1
fi

SHA=$(git rev-parse --short HEAD)
STUDIO=${STUDIO_IMAGE:-ghcr.io/geocine/aitoolkit-studio}

# kreata binaries for the worker image, from the krea-rust checkout next to
# this repo (KREATA_SRC); a failed build keeps whatever bin/ already holds
if ! bash ui-go/docker/kreata/build.sh; then
  echo "release.sh: kreata build failed; the image gets the binaries already in ui-go/docker/kreata/bin (if any)" >&2
fi
ui-go/scripts/build_and_push.sh --push
docker build -q --platform linux/amd64 -f ui-go/docker/studio-api.Dockerfile -t "$STUDIO:$SHA" -t "$STUDIO:latest" . >/dev/null
docker push -q "$STUDIO:$SHA"
docker push -q "$STUDIO:latest"
echo "Pushed $STUDIO:$SHA and :latest"

# keep ghcr small: only the newest 5 releases of each image (a failure here never fails the release)
python ui-go/scripts/ghcr_prune.py --apply || echo "release.sh: ghcr cleanup failed; run python ui-go/scripts/ghcr_prune.py --apply later"

# keep this machine small too: every release leaves a ~21 GB local worker
# image; drop the local tags of older releases (they stay on ghcr) and stale
# build cache, keeping this release and :latest
for repo in ghcr.io/geocine/aitoolkit-worker "$STUDIO"; do
  docker images --format '{{.Repository}}:{{.Tag}}' "$repo" | grep -v -e ":$SHA\$" -e ':latest$' -e ':kreata' | xargs -r docker rmi >/dev/null 2>&1 || true
done
docker image prune -f >/dev/null 2>&1 || true
docker builder prune -f --filter until=72h >/dev/null 2>&1 || true

if $GIT; then
  git push origin "$(git rev-parse --abbrev-ref HEAD)"
  echo "Pushed the branch: Dokploy's automatic deploy now pulls $SHA"
fi
