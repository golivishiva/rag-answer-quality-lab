"""Minimal OpenAI-compatible chat client with retry + on-disk cache."""
import hashlib
import json
import os
import time
import requests
from .config import CACHE_DIR, PROVIDERS, provider


class LLMUnavailable(RuntimeError):
    pass


def llm_enabled() -> bool:
    return provider() in PROVIDERS and bool(os.getenv("LLM_API_KEY"))


def chat(messages, temperature: float = 0.0, max_tokens: int = 500) -> str:
    if not llm_enabled():
        raise LLMUnavailable("Set LLM_PROVIDER and LLM_API_KEY (see .env.example)")
    prov = provider()
    cfg = PROVIDERS[prov]
    model = os.getenv("LLM_MODEL", cfg["model"])

    CACHE_DIR.mkdir(exist_ok=True)
    key = hashlib.sha256(json.dumps([prov, model, messages, temperature], sort_keys=True).encode()).hexdigest()
    cache_file = CACHE_DIR / f"{key}.txt"
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")

    headers = {"Authorization": f"Bearer {os.environ['LLM_API_KEY']}", "Content-Type": "application/json"}
    body = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    last_err = None
    for attempt in range(7):
        try:
            r = requests.post(cfg["url"], headers=headers, json=body, timeout=60)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(2 ** attempt, 30))
                last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                continue
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"].strip()
            cache_file.write_text(text, encoding="utf-8")
            time.sleep(float(os.getenv("LLM_SLEEP", "0.3")))  # be polite to free tiers
            return text
        except requests.RequestException as e:
            last_err = str(e)
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"LLM call failed after retries: {last_err}")
