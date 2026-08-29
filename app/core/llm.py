"""Qwen3 LLM client wrapper (Ollama local API).

Implements the strict anti-hallucination system prompt described in the PRD.
Qwen3:4b on Ollama 0.33.x doesn't respect think=false, so the model produces
reasoning before the actual answer. We post-process to extract just the answer.
"""

from __future__ import annotations

import logging
import re
from typing import List, Protocol

import requests

from app.config import settings

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = (
    "You are a retrieval-augmented assistant. Rules:\n"
    "1. Answer using ONLY the provided context.\n"
    "2. If the context lacks the answer, say: 'I cannot answer this based on the provided context.'\n"
    "3. Cite sources as [chunk_id] in square brackets.\n"
    "4. Output ONLY the final answer — no reasoning, no 'Let me...', no 'We are given...'."
)


class OllamaUnavailableError(RuntimeError):
    """Raised when the local Ollama server cannot be reached."""


class LLMClient(Protocol):
    def generate(self, query: str, contexts: List[str]) -> str: ...


def _build_user_prompt(query: str, contexts: List[str]) -> str:
    ctx_block = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts)) or "(no context provided)"
    return (
        f"Context:\n{ctx_block}\n\n"
        f"Question: {query}\n\n"
        f"Direct answer (1-3 sentences, cite [chunk_id]):"
    )


# Regex patterns for stripping Qwen3 thinking blocks
_THINK_XML_RE = re.compile(r".*?", re.DOTALL)
_THINK_TEXT_RE = re.compile(r"Thinking\.\.\..*?\.\.\.done thinking\.\.\.", re.DOTALL)


def _extract_answer(raw: str) -> str:
    """Extract the actual answer from Qwen3's verbose output.

    The model produces reasoning text, then eventually states the answer.
    We try several strategies in order of precision:
    1. Remove  blocks, return what's left.
    2. Look for "So, the answer is:" or similar patterns.
    3. Look for the last sentence containing a [citation].
    4. Fallback: return the last 300 chars.
    """
    # Strategy 1: Remove thinking blocks
    text = _THINK_XML_RE.sub("", raw)
    text = _THINK_TEXT_RE.sub("", text)
    text = text.strip()

    # If after stripping we have clean short text, return it
    if text and len(text) < 400 and not text.startswith("Hmm") and not text.startswith("We are given"):
        return text

    # Strategy 2: Look for explicit answer markers
    for pattern in [
        r"(?:So|Therefore|Thus),?\s+(?:the )?(?:final )?answer is[:\s]+(.+?)(?:\n\n|$)",
        r"(?:So|Therefore|Thus),?\s+(?:the )?answer[:\s]+(.+?)(?:\n\n|$)",
        r"Answer:\s*(.+?)(?:\n\n|$)",
        r"answer is[:\s]+(.+?)(?:\n\n|$)",
    ]:
        matches = re.findall(pattern, raw, re.DOTALL | re.IGNORECASE)
        if matches:
            answer = matches[-1].strip()
            if len(answer) > 5:
                return answer

    # Strategy 3: Find the last sentence with a [citation] bracket
    sentences = re.split(r"(?<=[.!?])\s+", raw)
    cited = [s.strip() for s in sentences if re.search(r"\[\w+[\w_]*\]", s)]
    if cited:
        # Return the last 1-3 cited sentences
        return " ".join(cited[-3:]).strip()

    # Strategy 4: Return the tail of the text
    if len(raw) > 500:
        return "..." + raw[-400:].strip()
    return raw.strip()


class Qwen3Client:
    """Real LLM client backed by the local Ollama server.

    Calls the Ollama REST API directly to control options precisely.
    """

    def __init__(self, model: str | None = None, base_url: str | None = None) -> None:
        self._model = model or settings.llm_model
        self._base_url = base_url or settings.ollama_base_url
        self._timeout = 300

    def is_reachable(self) -> bool:
        try:
            r = requests.get(f"{self._base_url}/api/tags", timeout=5)
            return r.status_code == 200
        except Exception:
            return False

    def generate(self, query: str, contexts: List[str]) -> str:
        prompt = _build_user_prompt(query, contexts)
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "think": False,
            "options": {
                "num_ctx": 2048,
                "num_predict": 768,  # enough for reasoning + complete final answer
                "temperature": 0.1,
            },
        }
        try:
            resp = requests.post(
                f"{self._base_url}/api/chat",
                json=payload,
                timeout=self._timeout,
            )
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
            answer = _extract_answer(content)
            if not answer:
                # Fallback: return raw content if extraction failed
                answer = content.strip()[:500]
            return answer
        except Exception as exc:
            raise OllamaUnavailableError(
                f"Ollama generation failed ({self._base_url}): {exc}"
            ) from exc


class StubLLM:
    """Deterministic offline LLM used in tests / when Ollama is absent."""

    def __init__(self) -> None:
        self.reachable = False

    def is_reachable(self) -> bool:
        return self.reachable

    def generate(self, query: str, contexts: List[str]) -> str:
        if not contexts:
            return "I cannot answer this based on the provided context."
        return f"[stub] {contexts[0][:200]}"
