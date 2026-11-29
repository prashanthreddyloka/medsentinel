"""Run the same extraction prompts against a local or hosted model."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass

PROVIDERS = ("local", "hosted", "mock")


@dataclass
class LLMReply:
    text: str
    latency_s: float
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLM:
    def __init__(self, provider: str, model: str | None = None, max_tokens: int = 1024):
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}. Choose from {', '.join(PROVIDERS)}.")
        self.provider = provider
        self.model = model or os.environ.get("MEDSENTINEL_MODEL") or ("mock" if provider == "mock" else "")
        if not self.model:
            raise ValueError("Set MEDSENTINEL_MODEL or pass --model to choose a model.")
        self.max_tokens = max_tokens
        if provider == "hosted":
            self.hosted_url = os.environ.get("MEDSENTINEL_HOSTED_URL")
            if not self.hosted_url or not self.hosted_url.startswith("https://"):
                raise ValueError("Set MEDSENTINEL_HOSTED_URL to the HTTPS messages endpoint.")
            try:
                self.hosted_headers = json.loads(os.environ.get("MEDSENTINEL_HOSTED_HEADERS", "{}"))
            except json.JSONDecodeError:
                raise ValueError("Set MEDSENTINEL_HOSTED_HEADERS to a JSON object.") from None
            if not isinstance(self.hosted_headers, dict) or not all(
                isinstance(value, str) for value in self.hosted_headers.values()
            ):
                raise ValueError("Set MEDSENTINEL_HOSTED_HEADERS to a JSON object with string values.")

    @property
    def name(self) -> str:
        return f"{self.provider}-{self.model}".replace("/", "_").replace(":", "_")

    def chat(self, system: str, user: str) -> LLMReply:
        start = time.perf_counter()
        reply = getattr(self, f"_{self.provider}")(system, user)
        reply.latency_s = round(time.perf_counter() - start, 3)
        return reply

    # -- providers ---------------------------------------------------------------------

    def _local(self, system: str, user: str) -> LLMReply:
        import requests

        host = os.environ.get("MEDSENTINEL_LOCAL_URL", "http://localhost:11434").rstrip("/")
        resp = requests.post(f"{host}/api/chat", timeout=600, json={
            "model": self.model,
            "stream": False,
            "format": "json",
            # num_ctx: Ollama's default context window is far smaller than a 12,000-character
            # letter plus instructions, and it cuts the prompt silently. 8192 tokens fits both.
            "options": {"temperature": 0, "num_predict": self.max_tokens,
                        "num_ctx": int(os.environ.get("MEDSENTINEL_NUM_CTX", "8192")),
                        # Optional CPU thread cap (the small GitHub runner needs a core left free).
                        **({"num_thread": int(os.environ["MEDSENTINEL_NUM_THREAD"])}
                           if os.environ.get("MEDSENTINEL_NUM_THREAD") else {})},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        })
        resp.raise_for_status()
        data = resp.json()
        return LLMReply(data["message"]["content"], 0.0,
                        data.get("prompt_eval_count"), data.get("eval_count"))

    def _hosted(self, system: str, user: str) -> LLMReply:
        import requests

        response = requests.post(self.hosted_url, headers=self.hosted_headers, timeout=600, allow_redirects=False, json={
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": 0,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        })
        if response.is_redirect:
            raise ValueError("Set MEDSENTINEL_HOSTED_URL to the final messages endpoint.")
        response.raise_for_status()
        data = response.json()
        text = "".join(block["text"] for block in data["content"] if block.get("type") == "text")
        usage = data.get("usage", {})
        return LLMReply(text, 0.0, usage.get("input_tokens"), usage.get("output_tokens"))

    def _mock(self, system: str, user: str) -> LLMReply:
        if "UK product:" in user:  # risk agent: "high" if any evidence says supply is at risk
            ids = re.findall(r"doc_id (\S+)", user)
            risky = "supply risk signal True" in user
            answer = {"risk": "high" if risky else "low", "reasons": "mock answer", "cited_doc_ids": ids[:1]}
            return LLMReply(json.dumps(answer), 0.0, 0, 0)
        if "UK products:" in user:  # linking: pick the first candidate
            return LLMReply('{"matches": [1]}', 0.0, 0, 0)
        # First sentence of the document, so the evidence check has something real to find.
        body = user.rsplit("<document>", 1)[-1].split("</document>", 1)[0]
        first = re.split(r"(?<=[.!?])\s", body.strip(), maxsplit=1)[0].strip()[:300]
        answer = {"company": "", "site_country": "", "ingredients": [], "problem_type": "other",
                  "severity": "low", "supply_risk_signal": False, "evidence_quote": first}
        return LLMReply(json.dumps(answer), 0.0, 0, 0)


def parse_json(text: str) -> dict | None:
    """Pull the first JSON object out of a reply, even if the model wrapped it in prose or ```."""
    text = text.strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start, end = text.find("{"), text.rfind("}")
        candidate = text[start:end + 1] if 0 <= start < end else None
    if candidate:
        try:
            obj = json.loads(candidate)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None
