"""The answering backends behind the router's one interface: answer(request) -> Answer.

- local_context: the personal context layer (reminders tool + hybrid search) with a local MLX model.
- local: a local MLX model on its own, for general requests.
- apple: Apple's on-device Foundation Model, through router/apple/afm.
- cloud: Claude through the Anthropic API, the stand-in for the "rented" model.

Only the cloud backend sends anything off the Mac, and the router never gives it a personal request.
"""

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "context"))

LOCAL_MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
CLOUD_MODEL = "claude-opus-5-5"
GENERAL_INSTRUCTION = "Answer clearly and correctly. Be concise: at most about 150 words unless code or a derivation needs more."


@dataclass
class Answer:
    backend: str
    text: str
    seconds: float
    left_device: bool


def load_env() -> None:
    """Reads ANTHROPIC_API_KEY from .env (git-ignored) if it isn't already in the environment."""
    env = ROOT / ".env"
    if "ANTHROPIC_API_KEY" in os.environ or not env.exists():
        return
    for line in env.read_text().splitlines():
        if line.strip().startswith("ANTHROPIC_API_KEY="):
            os.environ["ANTHROPIC_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")


ADAPTER = ROOT / "finetune/adapters"


class LocalModel:
    def __init__(self, model_id: str = LOCAL_MODEL, adapter: Path | None = None):
        """adapter: a LoRA adapter from milestone 4 (finetune/adapters), or None for the base model."""
        from mlx_lm import load
        self.model, self.tokenizer = load(model_id, adapter_path=str(adapter) if adapter else None)

    def generate(self, prompt: str, max_tokens: int = 400) -> str:
        from mlx_lm import stream_generate
        chat = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)
        return "".join(r.text for r in stream_generate(self.model, self.tokenizer, chat, max_tokens=max_tokens)).strip()


class LocalContext:
    """Milestone 2's pipeline: reminders tool + hybrid search, answered by the local model."""

    def __init__(self, local: LocalModel):
        import reminders_tool
        from answer import prompt_for
        from search2 import HybridSearch
        self.local, self.tool, self.prompt_for = local, reminders_tool, prompt_for
        self.index = HybridSearch()

    def answer(self, request: str) -> Answer:
        t0 = time.perf_counter()
        found = self.index.search(request, 5)
        prompt = self.prompt_for(request, found, self.tool.query(request), self.index.label)
        return Answer("local_context", self.local.generate(prompt, 250), time.perf_counter() - t0, False)


class Local:
    def __init__(self, local: LocalModel):
        self.local = local

    def answer(self, request: str) -> Answer:
        t0 = time.perf_counter()
        return Answer("local", self.local.generate(f"{GENERAL_INSTRUCTION}\n\n{request}"), time.perf_counter() - t0, False)


class Apple:
    BINARY = ROOT / "router/apple/afm"

    def answer(self, request: str) -> Answer:
        t0 = time.perf_counter()
        run = subprocess.run([str(self.BINARY)], input=f"{GENERAL_INSTRUCTION}\n\n{request}", capture_output=True, text=True, timeout=120)
        text = run.stdout.strip() if run.returncode == 0 else f"[apple model error: {run.stderr.strip()[:200]}]"
        return Answer("apple", text, time.perf_counter() - t0, False)


class Cloud:
    def __init__(self):
        load_env()
        import anthropic
        self.anthropic = anthropic
        self.client = anthropic.Anthropic()

    def answer(self, request: str) -> Answer:
        t0 = time.perf_counter()
        response = self.client.beta.messages.create(
            model=CLOUD_MODEL,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "medium"},
            system=GENERAL_INSTRUCTION,
            messages=[{"role": "user", "content": request}],
        )
        if response.stop_reason == "refusal":
            text = "[declined]"
        else:
            text = "".join(b.text for b in response.content if b.type == "text").strip()
        return Answer("cloud", text, time.perf_counter() - t0, True)


def cloud_available() -> bool:
    load_env()
    return bool(os.environ.get("ANTHROPIC_API_KEY"))
