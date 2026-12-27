"""Krea 2 through kreata (a Rust/Candle renderer) instead of the Python model.

The worker image ships kreata binaries under /app/kreata (one per GPU
generation). A generate request with model.backend == "kreata" runs here: the
engine drops any Python model it holds (kreata needs the VRAM), makes sure the
Krea 2 weights are on disk, and sends JSONL commands to a persistent warm
`kreata worker` subprocess. The worker keeps the INT8 DiT (+ GPU-Philox-baked
LoRAs) and VAE resident in VRAM across requests (ComfyUI-style residency on
>= 19 GiB GPUs, serial unload fallback on smaller cards) and streams progress /
latent preview logs on stderr.
"""

import atexit
import collections
import json
import os
import queue
import random
import re
import shutil
import subprocess
import threading
import time

KREATA_DIR = os.environ.get("KREATA_DIR", "/app/kreata")
REPO = "Comfy-Org/Krea-2"
SHARED_FILES = {
    "text_encoder": "text_encoders/qwen3vl_4b_fp8_scaled.safetensors",
    "vae": "vae/qwen_image_vae.safetensors",
}
CHECKPOINT_FILES = {
    "turbo": "diffusion_models/krea2_turbo_int8_convrot.safetensors",
    "raw": "diffusion_models/krea2_raw_int8_convrot.safetensors",
}
_VALID_UPSCALES = {"off", "sega", "yarn"}
_STANDARD_PIXELS_MAX = 1_200_000

_STEP = re.compile(r"denoise step step=(\d+) total=(\d+)")
_SAVED = re.compile(r"saved path=(\S+)")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_PREVIEW = re.compile(r"preview latent path=(\S+) shape=(\d+(?:x\d+)+)")
_DIT_LOAD = re.compile(r'phase="?dit_load"?.*?\bblock=(\d+)\b.*?\btotal=(\d+)\b')

_weights_lock = threading.Lock()
_worker_lock = threading.Lock()
_live_workers = set()


def _cleanup_all_workers():
    with _worker_lock:
        workers = list(_live_workers)
    for w in workers:
        try:
            w.kill()
        except Exception:
            pass


atexit.register(_cleanup_all_workers)


def _emit_preview(job, path, shape):
    """Send a step's latent (raw f32 BCHW from kreata) as the engine's latent
    frame, so the browser draws the preview like the Python engine's."""
    import numpy as np

    from .latent_preview import preview_info

    try:
        dims = [int(d) for d in shape.split("x")]
        arr = np.fromfile(path, dtype="<f4").reshape(dims)[:1].astype(np.float16)
        os.remove(path)
        extra = {}
        if not getattr(job, "_preview_sent", False):
            job._preview_sent = True
            extra["preview"] = preview_info("krea2", int(dims[1]), 2)
        job.emit(
            "latent",
            arr.tobytes(),
            step=job.step,
            total=job.total_steps,
            layout="BCHW",
            shape=list(arr.shape),
            dtype="float16",
            **extra,
        )
    except Exception as e:
        job.emit("status", message=f"latent preview skipped: {e}")


def binary():
    """The kreata build for this GPU, or None when none fits it."""
    try:
        import torch

        major, minor = torch.cuda.get_device_capability()
    except Exception:
        return None
    # cubins run on later minors of the same major (sm_80 -> 8.6, 8.9)
    name = {8: "kreata-sm80", 12: "kreata-sm120"}.get(major)
    if not name:
        return None
    path = os.path.join(KREATA_DIR, name)
    return path if os.access(path, os.X_OK) else None


def available():
    return binary() is not None


def checkpoint_for(model):
    ckpt = str((model or {}).get("checkpoint") or "").lower()
    if ckpt in CHECKPOINT_FILES:
        return ckpt
    arch = str((model or {}).get("arch") or "").lower()
    return "raw" if arch == "krea2" else "turbo"


def resolve_upscale(width, height, requested=None):
    """Pick kreata's --upscale mode.

    Standard ~1 MP non-square canvases (896x1184, 768x1344, etc.) use
    `--upscale off` when width*height <= 1_200_000 (default `sega` otherwise
    triggers whenever max(w, h) > 1024 and adds ~0.20 s/step). Genuine
    high-res renders (> 1.2 MP) default to `sega` unless explicitly overridden.
    """
    val = str(requested or "").strip().lower()
    if val in _VALID_UPSCALES:
        return val
    return "off" if (width * height) <= _STANDARD_PIXELS_MAX else "sega"


def ensure_weights(checkpoint, status):
    """The Krea 2 files kreata reads (Turbo or Raw DiT + shared TE & VAE),
    kept in the same Hugging Face cache (HF_HOME/hub) the Python engine uses."""
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    wanted = {checkpoint: CHECKPOINT_FILES[checkpoint], **SHARED_FILES}
    paths = {}
    with _weights_lock:
        for role, rel in wanted.items():
            cached = try_to_load_from_cache(REPO, rel)
            if not isinstance(cached, str):
                status(f"Downloading {os.path.basename(rel)} (first use)")
                cached = hf_hub_download(REPO, rel)
            paths[role] = cached
    return paths


class _RunContext:
    """Per-request stderr log parser attached to the persistent worker."""

    def __init__(self, engine, job, want_latents, has_loras, t0):
        self.engine = engine
        self.job = job
        self.want_latents = want_latents
        self.has_loras = has_loras
        self.t0 = t0
        self.sampling = False
        self.cache_hit = False
        self.said = set()
        self.tail = collections.deque(maxlen=20)
        self.lock = threading.Lock()
        self.closed = False

    def _say(self, msg):
        if msg not in self.said:
            self.said.add(msg)
            self.job.emit("status", message=msg)

    def close(self):
        with self.lock:
            self.closed = True

    def on_line(self, line):
        with self.lock:
            if self.closed:
                return
            self.tail.append(line)
            if self.job.cancel.is_set():
                return
            pv = _PREVIEW.search(line)
            if pv and self.want_latents:
                _emit_preview(self.job, pv.group(1), pv.group(2))
                return
            dl = _DIT_LOAD.search(line)
            if dl:
                blk, tot = int(dl.group(1)), int(dl.group(2))
                msg = (
                    f"Loading DiT / baking LoRAs ({blk}/{tot})"
                    if self.has_loras
                    else f"Loading DiT ({blk}/{tot})"
                )
                self.job.emit("status", message=msg)
                self.engine.status_cb(msg)
                return
            m = _STEP.search(line)
            if m:
                if not self.sampling:
                    self.sampling = True
                    self.job.emit("status", message="Sampling")
                self.job.step = int(m.group(1))
                self.job.total_steps = int(m.group(2))
                self.job.emit(
                    "progress",
                    step=self.job.step,
                    total=self.job.total_steps,
                    elapsed=round(time.perf_counter() - self.t0, 3),
                )
                self.engine.status_cb(f"Generating {self.job.step}/{self.job.total_steps}")
                return
            if "worker dit cache hit" in line:
                self.cache_hit = True
            elif "encoding prompt" in line:
                self._say("Encoding the prompt")
            elif "lora load" in line or "lora requant bake installed" in line:
                self._say("Applying LoRAs")
            elif "euler step=0" in line or "sampling (" in line:
                if self.cache_hit:
                    self._say("Sampling")
                else:
                    self._say(
                        "Loading DiT / baking LoRAs (step 0)…"
                        if self.has_loras
                        else "Loading DiT weights (step 0)…"
                    )
            elif "dit forward" in line:
                self._say("Sampling")
            elif "decode" in line and "vae" in line.lower() and self.sampling:
                self._say("Decoding")


class _KreataWorker:
    """Persistent `kreata worker` subprocess with background stderr/stdout readers."""

    def __init__(self, exe, upscale="off"):
        self.exe = exe
        self.upscale = upscale
        self._active = None
        self._tail = collections.deque(maxlen=40)
        self._stdout_q = queue.Queue()
        self.loaded_info = None
        self._closed = False

        env = dict(os.environ, RUST_LOG=os.environ.get("RUST_LOG", "info"), NO_COLOR="1")
        self.proc = subprocess.Popen(
            [exe, "worker", "--upscale", upscale],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        with _worker_lock:
            _live_workers.add(self)

        self._stderr_thread = threading.Thread(target=self._stderr_loop, daemon=True, name="kreata-stderr")
        self._stdout_thread = threading.Thread(target=self._stdout_loop, daemon=True, name="kreata-stdout")
        self._stderr_thread.start()
        self._stdout_thread.start()

        try:
            ready = self._read_response(timeout=30.0)
            if not ready.get("ok") or ready.get("event") != "ready":
                raise RuntimeError(f"unexpected kreata worker startup message: {ready}")
        except Exception:
            self.kill()
            raise

    def alive(self):
        return not self._closed and self.proc.poll() is None

    def set_active(self, ctx):
        self._active = ctx

    def recent_stderr(self, limit=4):
        return [l for l in list(self._tail)[-limit:] if l]

    def _stderr_loop(self):
        try:
            for raw in self.proc.stderr:
                line = _ANSI.sub("", raw.rstrip())
                self._tail.append(line)
                print(f"[kreata] {line}", flush=True)
                ctx = self._active
                if ctx is not None:
                    ctx.on_line(line)
        except Exception:
            pass

    def _stdout_loop(self):
        try:
            for raw in self.proc.stdout:
                line = raw.strip()
                if line:
                    self._stdout_q.put(line)
        except Exception:
            pass
        finally:
            self._stdout_q.put(None)

    def _read_response(self, *, cancel_event=None, timeout=None):
        deadline = (time.perf_counter() + timeout) if timeout is not None else None
        while True:
            if cancel_event is not None and cancel_event.is_set():
                self.kill()
                from .engine import GenerationCancelled

                raise GenerationCancelled()
            if deadline is not None and time.perf_counter() >= deadline:
                self.kill()
                tail = " | ".join(self.recent_stderr())
                raise RuntimeError(f"kreata worker timed out{f': {tail}' if tail else ''}")
            try:
                line = self._stdout_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if line is None:
                code = self.proc.poll()
                tail = " | ".join(self.recent_stderr())
                self.kill()
                raise RuntimeError(
                    f"kreata worker exited unexpectedly ({code})" + (f": {tail}" if tail else "")
                )
            try:
                return json.loads(line)
            except json.JSONDecodeError as e:
                self.kill()
                raise RuntimeError(f"kreata worker emitted invalid JSON ({e}): {line[:200]}")

    def request(self, payload, *, cancel_event=None, timeout=None):
        if not self.alive():
            raise BrokenPipeError("kreata worker is not running")
        line = json.dumps(payload, separators=(",", ":")) + "\n"
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
        return self._read_response(cancel_event=cancel_event, timeout=timeout)

    def unload(self, terminate=True):
        self.loaded_info = None
        if not self.alive():
            self.kill()
            return
        cmd = "quit" if terminate else "unload"
        try:
            self.request({"cmd": cmd}, timeout=15.0)
        except Exception:
            self.kill()
            return
        if terminate:
            try:
                self.proc.wait(timeout=5.0)
            except Exception:
                pass
            self.kill()

    def kill(self):
        self._closed = True
        self._active = None
        self.loaded_info = None
        proc = self.proc
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=5.0)
            except Exception:
                pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass
        with _worker_lock:
            _live_workers.discard(self)


def _get_worker(engine, exe, upscale):
    with _worker_lock:
        w = getattr(engine, "_kreata_worker", None)
        if w is not None and w.alive() and w.exe == exe and w.upscale == upscale:
            return w
        engine._kreata_worker = None
    if w is not None:
        w.unload(terminate=True)
    fresh = _KreataWorker(exe, upscale)
    with _worker_lock:
        engine._kreata_worker = fresh
    return fresh


def _kill_worker(engine):
    with _worker_lock:
        w = getattr(engine, "_kreata_worker", None)
        engine._kreata_worker = None
    if w is not None:
        w.kill()


def unload(engine, terminate=True):
    """Release kreata's warm VRAM (called by Engine.unload or before Python inference)."""
    with _worker_lock:
        w = getattr(engine, "_kreata_worker", None)
        if terminate:
            engine._kreata_worker = None
    if w is None:
        return
    try:
        w.unload(terminate=terminate)
    except Exception:
        w.kill()
        with _worker_lock:
            if getattr(engine, "_kreata_worker", None) is w:
                engine._kreata_worker = None


def active_info(engine):
    """Report warm kreata model state for Engine.health()."""
    w = getattr(engine, "_kreata_worker", None)
    if w is not None and w.alive() and w.loaded_info:
        return w.loaded_info
    return None


def _build_generate_payload(ckpt, paths, sample, model, out, preview_dir):
    """Build the JSON command for `kreata worker`."""
    seed = int(sample.get("seed", -1))
    if seed < 0:
        seed = random.randint(0, 2**31 - 1)
    width = int(sample.get("width") or 1024)
    height = int(sample.get("height") or 1024)
    default_steps = 28 if ckpt == "raw" else 8
    steps = int(sample.get("num_inference_steps") or default_steps)
    # in kreata any cfg above 0 runs two-pass CFG, so 1.0 and below mean off
    default_cfg = 3.5 if ckpt == "raw" else 0.0
    cfg = float(sample["guidance_scale"]) if "guidance_scale" in sample else default_cfg
    cfg = 0.0 if cfg <= 1.0 else cfg
    prompt = str(sample.get("prompt") or "")
    negative = str(sample.get("negative_prompt") or "")
    sampler = str(sample.get("sampler") or "euler")
    scheduler = str(sample.get("scheduler") or "krea")
    loras = [
        f"{l['path']}@{float(l.get('strength', 1.0))}"
        for l in (model.get("loras") or [])
        if not l.get("disabled") and l.get("path")
    ]
    upscale = resolve_upscale(width, height, sample.get("upscale") or model.get("upscale"))

    payload = {
        "cmd": "generate",
        "prompt": prompt,
        "negative_prompt": negative,
        "checkpoint": ckpt,
        ckpt: paths[ckpt],
        "text_encoder": paths["text_encoder"],
        "vae": paths["vae"],
        "width": width,
        "height": height,
        "steps": steps,
        "cfg": cfg,
        "seed": seed,
        "sampler": sampler,
        "scheduler": scheduler,
        "loras": loras,
        "output": out,
    }
    if preview_dir:
        payload["preview_dir"] = preview_dir

    # DBCache & late-step Phase 2 CFG apply to Krea 2 Raw only (omitted for Turbo or when off)
    if ckpt == "raw":
        db_thresh = sample.get("dbcache_threshold")
        if db_thresh is not None and float(db_thresh) > 0:
            payload["dbcache_threshold"] = float(db_thresh)
            for key in (
                "dbcache_blocks",
                "dbcache_tail_blocks",
                "dbcache_warmup",
                "dbcache_cooldown",
                "dbcache_max_consecutive",
            ):
                if sample.get(key) is not None:
                    payload[key] = int(sample[key])
        p2_sigma = sample.get("cfg_phase2_sigma")
        if cfg > 1.0 and p2_sigma is not None and float(p2_sigma) > 0:
            payload["cfg_phase2_sigma"] = float(p2_sigma)
            payload["cfg_phase2_scale"] = float(
                sample["cfg_phase2_scale"] if sample.get("cfg_phase2_scale") is not None else 1.0
            )

    return payload, upscale


def run(engine, job):
    """Render job with the persistent kreata worker. Mirrors Engine._run's frames."""
    from .engine import GenerationCancelled, _kind_for_ext

    job.status = "running"
    job.started_at = time.time()
    out_dir = os.path.join(engine.output_folder, job.request_id)
    os.makedirs(out_dir, exist_ok=True)
    preview_dir = None
    worker = None
    ctx = None
    try:
        exe = binary()
        if not exe:
            raise RuntimeError("kreata has no build for this GPU; use the Python engine")
        if engine.holder is not None or engine.pool.entries:
            job.emit("status", message="Freeing the GPU for kreata")
            engine._drop_holder()
            engine.pool.clear()
            from toolkit.basic import flush

            flush()
        ckpt = checkpoint_for(job.model)
        label = "Krea 2 Raw" if ckpt == "raw" else "Krea 2 Turbo"
        paths = ensure_weights(ckpt, lambda m: job.emit("status", message=m))
        if job.cancel.is_set():
            raise GenerationCancelled()

        s = {k: v for k, v in (job.sample or {}).items() if v is not None}
        want_latents = (job.stream or {}).get("latents", "raw") == "raw"
        if want_latents:
            preview_dir = os.path.join(out_dir, ".preview")
            os.makedirs(preview_dir, exist_ok=True)

        # Resolve seed before building filename so output path carries the real seed
        seed = int(s.get("seed", -1))
        if seed < 0:
            seed = random.randint(0, 2**31 - 1)
        s["seed"] = seed
        out = os.path.join(out_dir, f"kreata_s{seed}.png")

        payload, upscale = _build_generate_payload(ckpt, paths, s, job.model or {}, out, preview_dir)
        width = payload["width"]
        height = payload["height"]
        steps = payload["steps"]
        cfg = payload["cfg"]
        prompt = payload["prompt"]
        negative = payload["negative_prompt"]
        active_loras = [
            l for l in ((job.model or {}).get("loras") or []) if not l.get("disabled") and l.get("path")
        ]

        job.total_steps = steps
        sample_summary = {
            "prompt": prompt,
            "negative_prompt": negative,
            "width": width,
            "height": height,
            "num_inference_steps": steps,
            "guidance_scale": cfg,
            "seed": seed,
            "num_frames": 1,
            "fps": 1,
            "upscale": upscale,
        }
        for opt_key in (
            "dbcache_threshold",
            "dbcache_blocks",
            "dbcache_tail_blocks",
            "dbcache_warmup",
            "dbcache_cooldown",
            "dbcache_max_consecutive",
            "cfg_phase2_sigma",
            "cfg_phase2_scale",
        ):
            if opt_key in payload:
                sample_summary[opt_key] = payload[opt_key]

        job.emit(
            "start",
            model={**(job.model or {}), "checkpoint": ckpt, "loras": (job.model or {}).get("loras") or []},
            sample=sample_summary,
            modality="image",
            preview=None,
        )
        job.emit("status", message=f"Loading {label} (kreata)")
        engine.status_cb(f"Generating with kreata ({ckpt})")

        t0 = time.perf_counter()
        resp = None
        for attempt in range(2):
            worker = _get_worker(engine, exe, upscale)
            ctx = _RunContext(engine, job, want_latents, bool(active_loras), t0)
            worker.set_active(ctx)
            try:
                resp = worker.request(payload, cancel_event=job.cancel)
                break
            except (BrokenPipeError, OSError):
                ctx.close()
                worker.set_active(None)
                _kill_worker(engine)
                worker = None
                if attempt == 1:
                    raise
        ctx.close()
        worker.set_active(None)

        seconds = time.perf_counter() - t0
        if not resp or not resp.get("ok"):
            err_msg = (resp or {}).get("error") or "kreata worker returned an error"
            if any(k in err_msg.lower() for k in ("cuda", "out of memory", "oom")):
                _kill_worker(engine)
            raise RuntimeError(f"kreata error: {err_msg}")
        result_path = resp.get("path") or out
        if not os.path.isfile(result_path):
            tail = " | ".join(l for l in list(ctx.tail)[-4:] if l)
            raise RuntimeError(f"kreata produced no output file: {tail}")

        arch = (job.model or {}).get("arch") or ("krea2" if ckpt == "raw" else "krea2:turbo")
        worker.loaded_info = {
            "model": {
                "arch": arch,
                "backend": "kreata",
                "checkpoint": ckpt,
                "name_or_path": REPO,
                "upscale": upscale,
            },
            "arch": f"{arch} (kreata)",
            "loras": [
                {"path": l["path"], "strength": float(l.get("strength", 1.0))}
                for l in active_loras
            ],
            "lora_mode": "bake",
        }

        timing = f"Generated {label} (kreata) {width}x{height} in {seconds:.2f}s ({steps} steps, seed {seed})"
        print(f"[AITK] {timing}", flush=True)
        job.emit("status", message=timing)
        result = {
            "path": result_path,
            "relpath": os.path.relpath(result_path, engine.output_folder),
            "kind": _kind_for_ext("png"),
            "ext": "png",
            "bytes": os.path.getsize(result_path),
            "seed": seed,
            "width": width,
            "height": height,
            "num_frames": 1,
            "fps": 1,
            "seconds": round(seconds, 3),
            "steps": steps,
        }
        job.results.append(result)
        job.emit("result", **result)
        job.status = "done"
        engine.stats["generations"] += 1
    except (GenerationCancelled, KeyboardInterrupt) as e:
        _kill_worker(engine)
        job.status = "cancelled"
        job.error = "cancelled"
        engine.stats["cancelled"] += 1
        job.emit("error", message="cancelled" if isinstance(e, GenerationCancelled) else "engine stopping", cancelled=True)
        if isinstance(e, KeyboardInterrupt):
            raise
    except Exception as e:
        job.status = "error"
        job.error = f"{type(e).__name__}: {e}"
        engine.stats["errors"] += 1
        job.emit("error", message=job.error, cancelled=False)
    finally:
        if ctx is not None:
            ctx.close()
        if worker is not None:
            worker.set_active(None)
        if preview_dir:
            shutil.rmtree(preview_dir, ignore_errors=True)
        if job.status != "done":
            shutil.rmtree(out_dir, ignore_errors=True)
        job.finish()
