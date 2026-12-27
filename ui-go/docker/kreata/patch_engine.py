"""Hook kreata into the inference engine (run at image build time).

Adds to extensions_built_in/inference_engine/engine.py:
- a request with model.backend == "kreata" goes to kreata_backend.run
- a Python inference request or Engine.unload() unloads any warm kreata worker
- /health reports whether this GPU has a kreata build (Turbo & Raw) and active
  warm kreata model info when no Python holder is loaded.
Fails the build when an anchor moved.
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
    '        if (job.model or {}).get("backend") == "kreata":\n'
    "            from .kreata_backend import run as _kreata_run\n"
    "\n"
    "            return _kreata_run(self, job)\n"
    "        from .kreata_backend import unload as _kreata_unload\n"
    "\n"
    "        _kreata_unload(self)\n",
)
swap(
    "    def unload(self):\n",
    "    def unload(self):\n"
    "        from .kreata_backend import unload as _kreata_unload\n"
    "\n"
    "        _kreata_unload(self)\n",
)
swap(
    "            if self.holder is not None\n"
    "            else None,\n",
    "            if self.holder is not None\n"
    '            else __import__(__package__ + ".kreata_backend", fromlist=["active_info"]).active_info(self),\n',
)
swap(
    '            "pool": self.pool.stats(),\n',
    '            "pool": self.pool.stats(),\n'
    '            "kreata": __import__(__package__ + ".kreata_backend", fromlist=["available"]).available(),\n'
    '            "kreata_raw": __import__(__package__ + ".kreata_backend", fromlist=["available"]).available(),\n',
)
open(path, "w", encoding="utf-8").write(src)
print("patch_engine: kreata hooked into", path)
