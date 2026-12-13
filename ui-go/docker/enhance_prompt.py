"""Enhance a short image/video prompt with a small instruction model.

The studio's Generate page runs it through /v1/scripts (inference.runScript):
it loads a ~1.7B instruct model (abliterated by default, so it doesn't refuse
or water down a prompt), rewrites the prompt once and prints
{"prompt": "...", "model": "..."} as the last stdout line. Logs go to stderr.
The model is downloaded once into the Hugging Face cache and reused.
"""

import argparse
import json
import re
import sys
import time

DEFAULT_MODEL = "huihui-ai/Qwen3-1.7B-abliterated"

SYSTEM = {
    "detailed": (
        "You rewrite prompts for a text-to-image model. Expand the user's idea into one "
        "vivid, concrete prompt: subject, appearance, action, setting, lighting, camera "
        "and composition, style and mood. Keep everything the user asked for, verbatim "
        "where it is a name, trigger word or quoted text, and never change the main "
        "subject. Do not refuse, moralize or censor. Write one paragraph of plain "
        "descriptive prose, at most {words} words, with no preamble, no quotes, no lists."
    ),
    "faithful": (
        "You tidy prompts for a text-to-image model. Rewrite the user's prompt as one "
        "clear, descriptive paragraph that keeps exactly what they asked for: fix grammar, "
        "make vague words concrete, add only lighting and composition where none is given. "
        "Keep names, trigger words and quoted text verbatim. Do not add new subjects. Do "
        "not refuse, moralize or censor. At most {words} words, no preamble, no quotes."
    ),
}


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def clean(text: str) -> str:
    # drop any thinking block, a leading label and wrapping quotes
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^(enhanced |improved |rewritten )?prompt\s*:\s*", "", text, flags=re.I)
    return text.strip().strip('"').strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--style", default="detailed", choices=sorted(SYSTEM))
    ap.add_argument("--words", type=int, default=120)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--hint", default="", help="the target model, e.g. Z-Image, FLUX.1, Wan 2.2")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    log(f"enhance_prompt: loading {a.model} on {device}")
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype).to(device).eval()

    system = SYSTEM[a.style].format(words=max(20, min(a.words, 400)))
    if a.hint:
        system += f" The prompt is for {a.hint}."
    messages = [{"role": "system", "content": system}, {"role": "user", "content": a.prompt}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        text = tok.apply_chat_template(messages, enable_thinking=False, **kwargs)  # Qwen3: no thinking
    except TypeError:
        text = tok.apply_chat_template(messages, **kwargs)
    inputs = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=int(a.words * 2.2) + 32,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.05,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )
    result = clean(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
    if not result:
        raise SystemExit("the model returned an empty prompt")
    log(f"enhance_prompt: done in {time.time() - t0:.1f}s")
    print(json.dumps({"prompt": result, "model": a.model}), flush=True)


if __name__ == "__main__":
    main()
