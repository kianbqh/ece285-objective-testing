"""Run initial generation or the three paired repairs using the frozen, local model."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from design import ARMS, MODEL, OUT, REVISION, ROOT, SEEDS, SETTINGS, TASKS, feedback_text, messages

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HOME"] = str(ROOT / "pilot-week1/cache/huggingface")

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write(path, record):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["initial", "repair"])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--controlled", action="store_true", help="Repair six registered synthetic fixtures")
    args = parser.parse_args()
    seeds = SEEDS
    if args.controlled:
        if args.phase != "repair":
            raise ValueError("Controlled initial programs are prepared by controlled.py")
        from controlled import SEED
        args.out = args.out / "controlled"
        seeds = (SEED,)
    snapshot = Path(os.environ["HF_HOME"]) / "hub" / "models--Qwen--Qwen2.5-Coder-1.5B-Instruct" / "snapshots" / REVISION
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    net = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
                                               torch_dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
    torch.set_num_threads(4)
    for task in TASKS:
        for seed in seeds:
            uid = f"{task}-{seed}"
            for arm in (("initial",) if args.phase == "initial" else ARMS):
                out = args.out / "calls" / f"{uid}-{arm}.json"
                sampling_seed = seed if arm == "initial" else seed + 1
                if arm == "initial":
                    turns = messages(task)
                else:
                    initial = json.loads((args.out / "calls" / f"{uid}-initial.json").read_text(encoding="utf-8"))
                    feedback = json.loads((args.out / "public_feedback.json").read_text(encoding="utf-8"))[uid]
                    turns = messages(task, initial["response"], feedback_text(feedback, arm))
                rendered = tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)
                digest = sha(rendered)
                if out.exists():
                    old = json.loads(out.read_text(encoding="utf-8"))
                    if (old["prompt_sha256"], old["sampling_seed"], old["settings"], old["model_revision"]) != (
                        digest, sampling_seed, SETTINGS, REVISION):
                        raise ValueError(f"Archived settings or prompt differ for {out}")
                    continue
                inputs = tok(rendered, return_tensors="pt").to("cuda")
                torch.manual_seed(sampling_seed)
                torch.cuda.manual_seed_all(sampling_seed)
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.inference_mode():
                    ids = net.generate(**inputs, **SETTINGS, pad_token_id=tok.eos_token_id)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                generated = ids[0, inputs["input_ids"].shape[1]:]
                response = tok.decode(generated, skip_special_tokens=True)
                record = dict(program_id=uid, task=task, arm=arm, model=MODEL, model_revision=REVISION,
                              device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                              transformers=transformers.__version__, settings=SETTINGS, sampling_seed=sampling_seed,
                              messages=turns, prompt_sha256=digest, response=response, response_sha256=sha(response),
                              input_tokens=inputs["input_ids"].shape[1], output_tokens=len(generated),
                              seconds=elapsed, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                              ended_with_eos=int(generated[-1]) == tok.eos_token_id)
                write(out, record)
                print(uid, arm, len(generated), f"{elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
