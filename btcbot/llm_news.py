"""Optional: classify news headlines as bullish/bearish for BTC with Claude.

Much better at nuance than the word list (sarcasm, "no need to panic", company
names like "Bullish", altcoin news that merely mentions bitcoin). Results are
cached per headline on disk, so every headline is classified only once.

Needs Anthropic credentials (ANTHROPIC_API_KEY, or a profile from `ant auth login`).
If unavailable or a call fails, the bot silently falls back to the word list.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

log = logging.getLogger(__name__)

SYSTEM = """You rate crypto news headlines for their likely short-term (hours to a day) impact \
on the BITCOIN price.

For every headline return:
- score: a number from -1 (very bearish for BTC) to +1 (very bullish for BTC), 0 = neutral or unclear.
  Judge the actual meaning, not keywords: negations ("no need to panic"), denials, already-priced-in \
recaps, company names (e.g. the exchange "Bullish") and sarcasm matter.
- btc_relevance: 0..1, how much the headline is about Bitcoin or the overall crypto market \
(0 = unrelated, e.g. tech or altcoin-only news; 1 = directly about BTC).
- reason: at most 8 words.

Rate each headline independently. Return one item per input id."""

SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "score": {"type": "number"},
                    "btc_relevance": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["id", "score", "btc_relevance", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}


def _key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


class ClaudeHeadlineClassifier:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", batch_size: int = 40,
                 cache_path: str | Path = "state/news_llm_cache.json", max_cache: int = 5000,
                 client=None):
        self.model = model
        self.effort = effort
        self.batch_size = batch_size
        self.cache_path = Path(cache_path)
        self.max_cache = max_cache
        self._client = client
        self.disabled_reason: str | None = None
        self.cache: dict[str, dict] = {}
        if self.cache_path.exists():
            try:
                self.cache = json.loads(self.cache_path.read_text())
            except (OSError, ValueError):
                self.cache = {}

    @property
    def client(self):
        if self._client is None:
            import anthropic   # optional dependency
            self._client = anthropic.Anthropic()
        return self._client

    def _save(self) -> None:
        if len(self.cache) > self.max_cache:   # keep the newest entries
            self.cache = dict(list(self.cache.items())[-self.max_cache:])
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache))

    def _classify_batch(self, texts: list[str]) -> dict[int, dict]:
        listing = "\n".join(f"{i}. {t}" for i, t in enumerate(texts))
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=8000,
            system=SYSTEM,
            output_config={"effort": self.effort,
                           "format": {"type": "json_schema", "schema": SCHEMA}},
            # if a safety classifier declines, retry on a fallback model in the same call
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": f"Headlines:\n{listing}"}],
        )
        if response.stop_reason == "refusal":
            log.warning("Claude weigerde nieuwsclassificatie; woordenlijst wordt gebruikt")
            return {}
        text = next((b.text for b in response.content if b.type == "text"), "")
        data = json.loads(text)
        return {int(it["id"]): it for it in data.get("items", [])}

    def classify(self, items: list[tuple[str, str]]) -> dict[str, tuple[float, float]]:
        """items: [(title, summary)] -> {title: (score -1..1, relevance 0..1)} (cached + new)."""
        if self.disabled_reason:
            return self._from_cache(items)
        todo = [(t, s) for t, s in items if _key(t) not in self.cache]
        changed = False
        for start in range(0, len(todo), self.batch_size):
            chunk = todo[start:start + self.batch_size]
            texts = [f"{t} — {s[:200]}" if s else t for t, s in chunk]
            try:
                result = self._classify_batch(texts)
            except Exception as exc:
                name = type(exc).__name__
                text = str(exc).lower()
                no_credentials = "api_key" in text or "authentication method" in text
                if name in ("AuthenticationError", "PermissionDeniedError", "ImportError",
                            "ModuleNotFoundError") or no_credentials:
                    self.disabled_reason = f"{name}: {exc}"[:160]
                    if no_credentials:
                        log.warning("AI-nieuwsclassificatie uit: geen Anthropic-sleutel gevonden, de woordenlijst "
                                    "wordt gebruikt. Aanzetten: `ant auth login` of ANTHROPIC_API_KEY in .env "
                                    "(uitzetten: agents.sentiment.news.llm.enabled: false)")
                    else:
                        log.warning("AI-nieuwsclassificatie uitgeschakeld, woordenlijst gebruikt: %s",
                                    self.disabled_reason)
                else:
                    log.warning("AI-nieuwsclassificatie mislukt (%s), woordenlijst gebruikt", name)
                break
            for i, (title, _) in enumerate(chunk):
                it = result.get(i)
                if it is None:
                    continue
                self.cache[_key(title)] = {
                    "score": max(-1.0, min(1.0, float(it["score"]))),
                    "relevance": max(0.0, min(1.0, float(it["btc_relevance"]))),
                    "reason": str(it.get("reason", ""))[:80],
                }
                changed = True
        if changed:
            self._save()
        return self._from_cache(items)

    def _from_cache(self, items: list[tuple[str, str]]) -> dict[str, tuple[float, float]]:
        out = {}
        for title, _ in items:
            hit = self.cache.get(_key(title))
            if hit:
                out[title] = (hit["score"], hit["relevance"])
        return out
