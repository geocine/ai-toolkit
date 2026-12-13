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

ui-go/scripts/build_and_push.sh --push
docker build -q --platform linux/amd64 -f ui-go/docker/studio-api.Dockerfile -t "$STUDIO:$SHA" -t "$STUDIO:latest" . >/dev/null
docker push -q "$STUDIO:$SHA"
docker push -q "$STUDIO:latest"
echo "Pushed $STUDIO:$SHA and :latest"

# keep ghcr small: only the newest 5 releases of each image (a failure here never fails the release)
python ui-go/scripts/ghcr_prune.py --apply || echo "release.sh: ghcr cleanup failed; run python ui-go/scripts/ghcr_prune.py --apply later"

if $GIT; then
  git push origin "$(git rev-parse --abbrev-ref HEAD)"
  echo "Pushed the branch: Dokploy's automatic deploy now pulls $SHA"
fi
