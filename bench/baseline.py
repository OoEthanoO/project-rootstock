"""Milestone 1 baseline: how fast and how big small models are on this Mac.

Runs the same three tasks on each model and records time to the first token,
prompt (prefill) and generation speed, and peak memory. Results go to
results/baseline.json and results/baseline.md.

    .venv/bin/python bench/baseline.py
"""

import json
import platform
import subprocess
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load, stream_generate

MODELS = [
    "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
    "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
    "mlx-community/Qwen2.5-3B-Instruct-4bit",
    "mlx-community/Qwen2.5-7B-Instruct-4bit",
]

# A stand-in for "personal context": about 1,500 tokens of notes the model must read.
NOTES = "\n".join(
    f"- Note {i}: Robotics meeting moved to room {100 + i}; bring the catapult arm and the spare servo."
    for i in range(60)
)

TASKS = {
    "short question": "In two sentences, what does a GPU register do?",
    "long context": NOTES + "\n\nFrom the notes above, which room is note 42's meeting in? Answer with the room number only.",
    "reasoning": "A class has 16 students. Each pair of students shakes hands once. How many handshakes are there? Explain briefly.",
}

MAX_TOKENS = 256
ROOT = Path(__file__).resolve().parent.parent


def run(model_id: str) -> dict:
    t0 = time.perf_counter()
    model, tokenizer = load(model_id)
    load_s = time.perf_counter() - t0
    # Warm-up so the first timed task doesn't pay for kernel compilation.
    for _ in stream_generate(model, tokenizer, "Hi", max_tokens=4):
        pass
    tasks = {}
    for name, text in TASKS.items():
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
        mx.reset_peak_memory()
        start = time.perf_counter()
        first = None
        last = None
        answer = ""
        for response in stream_generate(model, tokenizer, prompt, max_tokens=MAX_TOKENS):
            if first is None:
                first = time.perf_counter() - start
            answer += response.text
            last = response
        tasks[name] = {
            "prompt_tokens": last.prompt_tokens,
            "time_to_first_token_s": round(first, 3),
            "prompt_tokens_per_s": round(last.prompt_tps, 1),
            "generated_tokens": last.generation_tokens,
            "generation_tokens_per_s": round(last.generation_tps, 1),
            "peak_memory_gb": round(last.peak_memory, 3),
            "answer": answer.strip(),
        }
    del model
    mx.clear_cache()
    return {"model": model_id, "load_s": round(load_s, 2), "tasks": tasks}


def main() -> None:
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    memory_gb = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30
    results = {
        "machine": f"{chip}, {memory_gb:.0f} GB, macOS {platform.mac_ver()[0]}",
        "mlx": mx.__version__,
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "runs": [],
    }
    for model_id in MODELS:
        print(f"running {model_id}", flush=True)
        results["runs"].append(run(model_id))
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "baseline.json").write_text(json.dumps(results, indent=2))

    lines = [
        f"# Baseline ({results['date']})",
        "",
        f"{results['machine']}, MLX {results['mlx']}. 4-bit Qwen2.5 Instruct models; up to {MAX_TOKENS} tokens generated.",
        "",
        "| Model | Task | Prompt tokens | First token (s) | Prefill tok/s | Generation tok/s | Peak memory (GB) |",
        "|---|---|---|---|---|---|---|",
    ]
    for run_ in results["runs"]:
        name = run_["model"].split("/")[1].replace("-Instruct-4bit", "")
        for task, r in run_["tasks"].items():
            lines.append(
                f"| {name} | {task} | {r['prompt_tokens']} | {r['time_to_first_token_s']} | "
                f"{r['prompt_tokens_per_s']} | {r['generation_tokens_per_s']} | {r['peak_memory_gb']} |"
            )
    lines += ["", "## Answers", ""]
    for run_ in results["runs"]:
        lines.append(f"### {run_['model'].split('/')[1]}")
        for task, r in run_["tasks"].items():
            lines.append(f"- **{task}:** {r['answer'][:300]}")
        lines.append("")
    (out / "baseline.md").write_text("\n".join(lines))
    print("\n".join(lines[:6 + 3 * len(MODELS)]))


if __name__ == "__main__":
    main()
