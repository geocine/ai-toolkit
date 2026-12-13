"""Delete all but the newest KEEP releases of the studio and worker images from ghcr.

Each release is an image index plus untagged children (the platform image and its
attestation). The children of every kept index are kept too, so a kept tag never breaks.
Run by release.sh after a push; needs `gh` signed in with delete:packages and docker buildx.

  python ui-go/scripts/ghcr_prune.py            # dry run
  python ui-go/scripts/ghcr_prune.py --apply    # delete
"""
import json
import subprocess
import sys

OWNER = 'geocine'
PACKAGES = ['aitoolkit-studio', 'aitoolkit-worker']
KEEP = 5


def versions(pkg):
    out = subprocess.run(['gh', 'api', '--paginate', f'/user/packages/container/{pkg}/versions?per_page=100'], capture_output=True, text=True, check=True).stdout
    vers = []
    for chunk in out.replace('][', ']\n[').splitlines():
        if chunk.strip():
            vers += json.loads(chunk)
    return sorted(vers, key=lambda v: v['created_at'], reverse=True)


def children(pkg, tag):
    raw = subprocess.run(['docker', 'buildx', 'imagetools', 'inspect', '--raw', f'ghcr.io/{OWNER}/{pkg}:{tag}'], capture_output=True, text=True, check=True).stdout
    return {m['digest'] for m in json.loads(raw).get('manifests', [])}


def main():
    apply = '--apply' in sys.argv
    for pkg in PACKAGES:
        vers = versions(pkg)
        kept = [v for v in vers if v['metadata']['container']['tags']][:KEEP]
        protect = {v['name'] for v in kept}
        try:
            for v in kept:
                protect |= children(pkg, v['metadata']['container']['tags'][0])
        except Exception as e:  # never delete without knowing what the kept tags need
            print(f'ghcr_prune: {pkg}: could not read a kept image ({e}); skipped')
            continue
        gone = [v for v in vers if v['name'] not in protect]
        failed = 0
        if apply:
            for v in gone:
                r = subprocess.run(['gh', 'api', '-X', 'DELETE', f'/user/packages/container/{pkg}/versions/{v["id"]}'], capture_output=True, text=True)
                failed += r.returncode != 0
        verb = 'deleted' if apply else 'would delete'
        print(f'ghcr_prune: {pkg}: kept the newest {len(kept)} releases, {verb} {len(gone) - failed} old entries' + (f' ({failed} failed)' if failed else ''))


if __name__ == '__main__':
    main()
