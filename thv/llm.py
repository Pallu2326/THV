"""LLM generator Phi_gen (Eq. 5). Backends are interchangeable.

- OpenAIChat: any OpenAI-compatible endpoint. Covers the OpenAI API (gpt-4-turbo),
  a vLLM server (Llama-3-8B/70B-Instruct) and Ollama (http://localhost:11434/v1).
- HFLocal:    transformers pipeline in-process (Llama-3-8B-Instruct on a GPU).
- EchoLLM:    deterministic stand-in for tests only. Never use it for reported results.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass


@dataclass
class Generation:
    text: str
    model: str
    seconds: float
    usage: dict


class LLM:
    name = "base"

    def generate(self, prompt: str, *, temperature: float, top_p: float,
                 max_tokens: int, seed: int | None = None) -> Generation:
        raise NotImplementedError


class OpenAIChat(LLM):
    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None,
                 timeout: float | None = None):
        self.model = model
        self.name = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL")
                         or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
        # Seconds to wait for one draft. CPU inference of a long contract can take
        # well over 10 minutes; override with THV_LLM_TIMEOUT or --timeout.
        self.timeout = timeout or float(os.environ.get("THV_LLM_TIMEOUT", "1800"))

    def generate(self, prompt, *, temperature, top_p, max_tokens, seed=None):
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature, "top_p": top_p, "max_tokens": max_tokens}
        if seed is not None:
            body["seed"] = seed
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            out = json.loads(resp.read())
        dt = time.perf_counter() - t0
        return Generation(out["choices"][0]["message"]["content"], self.model, dt,
                          out.get("usage", {}))


class HFLocal(LLM):
    def __init__(self, model: str = "meta-llama/Meta-Llama-3-8B-Instruct", device_map="auto"):
        from transformers import pipeline  # heavy import, only when used
        self.model = model
        self.name = model
        self.pipe = pipeline("text-generation", model=model, device_map=device_map,
                             torch_dtype="auto")

    def generate(self, prompt, *, temperature, top_p, max_tokens, seed=None):
        import torch
        if seed is not None:
            torch.manual_seed(seed)
        msgs = [{"role": "user", "content": prompt}]
        t0 = time.perf_counter()
        out = self.pipe(msgs, max_new_tokens=max_tokens, do_sample=temperature > 0,
                        temperature=max(temperature, 1e-5), top_p=top_p)
        dt = time.perf_counter() - t0
        text = out[0]["generated_text"][-1]["content"]
        return Generation(text, self.model, dt, {})


class EchoLLM(LLM):
    """Test double: returns a fixed contract (or a callable's output). Not a model."""
    name = "echo-test-double"

    def __init__(self, responder):
        self.responder = responder

    def generate(self, prompt, *, temperature, top_p, max_tokens, seed=None):
        t0 = time.perf_counter()
        text = self.responder(prompt) if callable(self.responder) else str(self.responder)
        return Generation(text, self.name, time.perf_counter() - t0, {})


def make_llm(spec: str) -> LLM:
    """Build a backend from a spec string.

    openai:gpt-4-turbo                         OpenAI API (OPENAI_API_KEY)
    vllm:meta-llama/Meta-Llama-3-8B-Instruct@http://localhost:8000/v1
    ollama:llama3:8b                           Ollama on localhost:11434
    hf:meta-llama/Meta-Llama-3-8B-Instruct     transformers, in-process
    """
    kind, _, rest = spec.partition(":")
    if kind == "openai":
        return OpenAIChat(rest)
    if kind == "vllm":
        model, _, url = rest.partition("@")
        return OpenAIChat(model, base_url=url or "http://localhost:8000/v1")
    if kind == "ollama":
        return OpenAIChat(rest, base_url="http://localhost:11434/v1")
    if kind == "hf":
        return HFLocal(rest)
    raise ValueError(f"Unknown LLM spec {spec!r}")
