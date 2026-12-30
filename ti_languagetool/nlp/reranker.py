"""Optional client for the TiRoBERTa contextual masked-LM suggestion reranker & predictor."""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import httpx

from .speller import _geez_edit_distance


@dataclass
class RerankQuery:
    left_context: str
    right_context: str
    candidates: List[Tuple[str, float]]  # [(word, edit_cost), ...]
    target_word: str = ""


class TiRoBERTaReranker:
    """Batched HTTP client for tiroberta-api /rank-suggestions with mask prediction & graceful fallback."""

    def __init__(
        self,
        base_url: Optional[str],
        *,
        timeout_seconds: float = 2.5,
        edit_cost_weight: float = 1.5,
        client: Optional[httpx.Client] = None,
    ):
        self.base_url = (base_url or "").strip().rstrip("/") or None
        self.timeout_seconds = timeout_seconds
        self.edit_cost_weight = edit_cost_weight
        self._client = client

    @property
    def enabled(self) -> bool:
        return bool(self.base_url)

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(base_url=self.base_url, timeout=self.timeout_seconds)
        return self._client

    def post_rank(self, payload_items: List[dict]) -> Optional[List[dict]]:
        if not self.enabled or not payload_items:
            return None
        try:
            resp = self._get_client().post("/rank-suggestions", json={"items": payload_items})
            if resp.status_code != 200:
                return None
            results = resp.json().get("results")
            if not isinstance(results, list) or len(results) != len(payload_items):
                return None
            return results
        except Exception:
            return None

    def rerank_batch(
        self,
        queries: List[RerankQuery],
        *,
        is_valid_word: Optional[Callable[[str], bool]] = None,
        mask_top_k: int = 10,
    ) -> Optional[List[List[str]]]:
        """
        Rerank DFA candidates and blend in context-predicted valid words (from TiRoBERTa fill-mask)
        when close enough in Ge'ez edit distance. Keeps curated overrides (cost < 0.20) pinned first.
        """
        if not self.enabled or not queries:
            return None

        payload_items: List[dict] = []
        pinned_prefixes: List[List[str]] = []
        rerank_indices: List[int] = []

        for idx, q in enumerate(queries):
            pinned = [w for w, c in q.candidates if c < 0.20]
            flexible = [(w, c) for w, c in q.candidates if c >= 0.20]
            pinned_prefixes.append(pinned)
            if flexible or mask_top_k > 0:
                rerank_indices.append(idx)
                payload_items.append(
                    {
                        "left_context": q.left_context,
                        "right_context": q.right_context,
                        "candidates": [{"word": w, "edit_cost": round(float(c), 4)} for w, c in flexible],
                        "edit_cost_weight": self.edit_cost_weight,
                        "mask_top_k": mask_top_k,
                    }
                )

        results = self.post_rank(payload_items)
        if results is None:
            return None

        output: List[List[str]] = [[w for w, _ in q.candidates] for q in queries]
        for q_idx, res_obj in zip(rerank_indices, results):
            q = queries[q_idx]
            scored: Dict[str, float] = {}
            for s in res_obj.get("suggestions", []):
                if "word" in s and "combined_score" in s:
                    scored[s["word"]] = float(s["combined_score"])

            # Blend contextually predicted words that are valid in DFA and edit-proximate to the typo
            if q.target_word:
                max_dist = max(2.2, 0.55 * len(q.target_word))
                for mp in res_obj.get("mask_predictions", []):
                    mword = mp.get("word", "")
                    if not mword or mword == q.target_word or mword in scored:
                        continue
                    if is_valid_word is not None and not is_valid_word(mword):
                        continue
                    dist = _geez_edit_distance(q.target_word, mword)
                    if dist <= max_dist:
                        mlm_score = float(mp.get("mlm_score", -10.0))
                        scored[mword] = mlm_score - (self.edit_cost_weight * dist)

            if scored:
                ranked = [w for w, _ in sorted(scored.items(), key=lambda kv: kv[1], reverse=True)]
                pinned = pinned_prefixes[q_idx]
                output[q_idx] = pinned + [w for w in ranked if w not in pinned]

        return output
