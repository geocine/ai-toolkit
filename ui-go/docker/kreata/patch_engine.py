"""Hook kreata into the inference engine (run at image build time).

Adds to extensions_built_in/inference_engine/engine.py: a request with
model.backend == "kreata" goes to kreata_backend.run, and /health reports
whether this GPU has a kreata build. Fails the build when an anchor moved.
"""

import sys

path = sys.argv[1]
src = open(path, encoding="utf-8").read()


def swap(anchor, new):
    global src
    if src.count(anchor) != 1:
        sys.exit(f"patch_engine: anchor not found once: {anchor!r}")
    src = src.replace(anchor, new)


swap(
    "    def _run(self, job: GenerationJob):\n",
    "    def _run(self, job: GenerationJob):\n"
    "        if (job.model or {}).get(\"backend\") == \"kreata\":\n"
    "            from .kreata_backend import run as _kreata_run\n"
    "\n"
    "            return _kreata_run(self, job)\n",
)
swap(
    '            "pool": self.pool.stats(),\n',
    '            "pool": self.pool.stats(),\n'
    '            "kreata": __import__(__package__ + ".kreata_backend", fromlist=["available"]).available(),\n'
    '            "kreata_raw": __import__(__package__ + ".kreata_backend", fromlist=["available"]).available(),\n',
)
open(path, "w", encoding="utf-8").write(src)
print("patch_engine: kreata hooked into", path)
