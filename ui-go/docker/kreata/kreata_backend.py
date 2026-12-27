"""Krea 2 through kreata (a Rust/Candle renderer) instead of the Python model.

The worker image ships kreata binaries under /app/kreata (one per GPU
generation). A generate request with model.backend == "kreata" runs here: the
engine drops any Python model it holds (kreata needs the VRAM), makes sure the
Krea 2 Turbo weights are on disk, runs `kreata generate` once and turns its log
into the engine's status / progress / result frames. kreata reloads weights
each run; the page cache keeps repeats fast.
"""

import os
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
_STEP = re.compile(r"denoise step step=(\d+) total=(\d+)")
_SAVED = re.compile(r"saved path=(\S+)")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_PREVIEW = re.compile(r"preview latent path=(\S+) shape=(\d+(?:x\d+)+)")
_weights_lock = threading.Lock()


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
        job.emit("latent", arr.tobytes(), step=job.step, total=job.total_steps, layout="BCHW", shape=list(arr.shape), dtype="float16", **extra)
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


def run(engine, job):
    """Render job with kreata. Mirrors Engine._run's frames and bookkeeping."""
    from .engine import GenerationCancelled, _kind_for_ext

    job.status = "running"
    job.started_at = time.time()
    out_dir = os.path.join(engine.output_folder, job.request_id)
    os.makedirs(out_dir, exist_ok=True)
    proc = None
    try:
        exe = binary()
        if not exe:
            raise RuntimeError("kreata has no build for this GPU; use the Python engine")
        if engine.holder is not None or engine.pool.entries:
            job.emit("status", message="Freeing the GPU for kreata")
            engine.unload()
        ckpt = checkpoint_for(job.model)
        label = "Krea 2 Raw" if ckpt == "raw" else "Krea 2 Turbo"
        paths = ensure_weights(ckpt, lambda m: job.emit("status", message=m))
        if job.cancel.is_set():
            raise GenerationCancelled()

        s = {k: v for k, v in (job.sample or {}).items() if v is not None}
        seed = int(s.get("seed", -1))
        if seed < 0:
            seed = random.randint(0, 2**31 - 1)
        width = int(s.get("width") or 1024)
        height = int(s.get("height") or 1024)
        default_steps = 28 if ckpt == "raw" else 8
        steps = int(s.get("num_inference_steps") or default_steps)
        # in kreata any cfg above 0 runs two-pass CFG, so 1.0 and below mean off
        default_cfg = 3.5 if ckpt == "raw" else 0.0
        cfg = float(s["guidance_scale"]) if "guidance_scale" in s else default_cfg
        cfg = 0.0 if cfg <= 1.0 else cfg
        prompt = str(s.get("prompt") or "")
        negative = str(s.get("negative_prompt") or "")
        out = os.path.join(out_dir, f"kreata_s{seed}.png")
        args = [
            exe, "generate", prompt,
            "--checkpoint", ckpt,
            f"--{ckpt}", paths[ckpt],
            "--text-encoder", paths["text_encoder"], "--vae", paths["vae"],
            "--seed", str(seed), "--width", str(width), "--height", str(height),
            "--steps", str(steps), "--cfg", str(cfg), "-o", out,
        ]
        if negative:
            args += ["--negative-prompt", negative]
        for l in job.model.get("loras") or []:
            if l.get("disabled") or not l.get("path"):
                continue
            args += ["--lora", f"{l['path']}@{float(l.get('strength', 1.0))}"]

        job.total_steps = steps
        job.emit(
            "start",
            model={**job.model, "checkpoint": ckpt, "loras": job.model.get("loras") or []},
            sample={
                "prompt": prompt, "negative_prompt": negative, "width": width, "height": height,
                "num_inference_steps": steps, "guidance_scale": cfg, "seed": seed, "num_frames": 1, "fps": 1,
            },
            modality="image",
            preview=None,
        )
        job.emit("status", message=f"Loading {label} (kreata)")
        engine.status_cb(f"Generating with kreata ({ckpt})")
        env = dict(os.environ, RUST_LOG=os.environ.get("RUST_LOG", "info"), NO_COLOR="1")
        # live preview: kreata writes each step's latent here (KREATA_PREVIEW_DIR)
        want_latents = (job.stream or {}).get("latents", "raw") == "raw"
        if want_latents:
            preview_dir = os.path.join(out_dir, ".preview")
            os.makedirs(preview_dir, exist_ok=True)
            env["KREATA_PREVIEW_DIR"] = preview_dir
        t0 = time.perf_counter()
        proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        tail = []
        sampling = False
        said = set()

        def say(msg):  # each phase once (kreata logs several lines per phase)
            if msg not in said:
                said.add(msg)
                job.emit("status", message=msg)

        for raw in proc.stdout:
            line = _ANSI.sub("", raw.rstrip())
            tail = (tail + [line])[-20:]
            print(f"[kreata] {line}", flush=True)
            if job.cancel.is_set():
                proc.kill()
                raise GenerationCancelled()
            pv = _PREVIEW.search(line)
            if pv and want_latents:
                _emit_preview(job, pv.group(1), pv.group(2))
                continue
            m = _STEP.search(line)
            if m:
                if not sampling:
                    sampling = True
                    job.emit("status", message="Sampling")
                job.step = int(m.group(1))
                job.total_steps = int(m.group(2))
                job.emit("progress", step=job.step, total=job.total_steps, elapsed=round(time.perf_counter() - t0, 3))
                engine.status_cb(f"Generating {job.step}/{job.total_steps}")
            elif "encoding prompt" in line:
                say("Encoding the prompt")
            elif "lora load" in line:
                say("Applying LoRAs")
            elif "euler step=0" in line or "sampling (" in line:
                has_loras = any(not l.get("disabled") and l.get("path") for l in (job.model.get("loras") or []))
                say("Loading DiT & baking LoRAs (step 0)…" if has_loras else "Loading DiT weights (step 0)…")
            elif "dit forward" in line:
                say("Sampling")
            elif "decode" in line and "vae" in line.lower() and sampling:
                say("Decoding")
        code = proc.wait()
        if want_latents:
            shutil.rmtree(preview_dir, ignore_errors=True)
        seconds = time.perf_counter() - t0
        if code != 0 or not os.path.isfile(out):
            raise RuntimeError(f"kreata exited {code}: " + " | ".join(l for l in tail[-4:] if l))
        timing = f"Generated {label} (kreata) {width}x{height} in {seconds:.2f}s ({steps} steps, seed {seed})"
        print(f"[AITK] {timing}", flush=True)
        job.emit("status", message=timing)
        result = {
            "path": out,
            "relpath": os.path.relpath(out, engine.output_folder),
            "kind": _kind_for_ext("png"),
            "ext": "png",
            "bytes": os.path.getsize(out),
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
    except GenerationCancelled:
        job.status = "cancelled"
        job.error = "cancelled"
        engine.stats["cancelled"] += 1
        job.emit("error", message="cancelled", cancelled=True)
    except Exception as e:
        job.status = "error"
        job.error = f"{type(e).__name__}: {e}"
        engine.stats["errors"] += 1
        job.emit("error", message=job.error, cancelled=False)
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
        if job.status != "done":
            shutil.rmtree(out_dir, ignore_errors=True)
        job.finish()
