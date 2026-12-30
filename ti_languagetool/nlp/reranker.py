"""Optional client for the TiRoBERTa contextual masked-LM suggestion reranker."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import httpx


@dataclass
class RerankQuery:
    left_context: str
    right_context: str
    candidates: List[Tuple[str, float]]  # [(word, edit_cost), ...]


class TiRoBERTaReranker:
    """Batched HTTP client for tiroberta-api /rank-suggestions with graceful fallback."""

    def __init__(
        self,
        base_url: Optional[str],
        *,
        timeout_seconds: float = 2.5,
        client: Optional[httpx.Client] = None,
    ):
        self.base_url = (base_url or "").strip().rstrip("/") or None
        self.timeout_seconds = timeout_seconds
        self._client = client

    @property
    def enabled(self) -> bool:
        return bool(self.base_url)

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(base_url=self.base_url, timeout=self.timeout_seconds)
        return self._client

    def rerank_batch(self, queries: List[RerankQuery]) -> Optional[List[List[str]]]:
        """
        Rerank candidate lists in sentence context via POST /rank-suggestions.
        Keeps curated overrides (edit_cost < 0.20) pinned first and returns None on any error.
        """
        if not self.enabled or not queries:
            return None

        payload_items = []
        pinned_prefixes: List[List[str]] = []
        rerank_indices: List[int] = []

        for idx, q in enumerate(queries):
            pinned = [w for w, c in q.candidates if c < 0.20]
            flexible = [(w, c) for w, c in q.candidates if c >= 0.20]
            pinned_prefixes.append(pinned)
            if len(flexible) >= 2:
                rerank_indices.append(idx)
                payload_items.append(
                    {
                        "left_context": q.left_context,
                        "right_context": q.right_context,
                        "candidates": [{"word": w, "edit_cost": round(float(c), 4)} for w, c in flexible],
                    }
                )

        if not payload_items:
            return None

        try:
            resp = self._get_client().post("/rank-suggestions", json={"items": payload_items})
            if resp.status_code != 200:
                return None
            data = resp.json()
            results = data.get("results")
            if not isinstance(results, list) or len(results) != len(rerank_indices):
                return None
        except Exception:
            return None

        output: List[List[str]] = [
            [w for w, _ in q.candidates] for q in queries
        ]
        for q_idx, res_obj in zip(rerank_indices, results):
            ranked = [s["word"] for s in res_obj.get("suggestions", []) if "word" in s]
            if ranked:
                pinned = pinned_prefixes[q_idx]
                merged = pinned + [w for w in ranked if w not in pinned]
                output[q_idx] = merged
        return output
