"""Fast Tigrinya DFA spell checker backed by ti_pyfoma's minimized automaton."""

import gzip
import heapq
import pickle
import time
from pathlib import Path
from typing import AbstractSet, Dict, List, Optional, Tuple

from .geez import ETHIOPIC_WORD_RE, geez_sub_cost, labiovelar_variants, normalize_geez


class TigrinyaDFASpeller:
    """Exact O(|w|) DFA lookup + Ge'ez-aware weighted beam edit-distance suggestions."""

    def __init__(self, dfa_path: Path):
        self.dfa_path = dfa_path
        self._loaded = False
        self._init_id: int = 0
        self._is_final: List[bool] = []
        self._trans: List[Dict[str, int]] = []
        self.freqs: Dict[str, int] = {}
        self.meta: dict = {}
        self.load_seconds: float = 0.0

    @classmethod
    def from_words(cls, words: List[str], freqs: Optional[Dict[str, int]] = None) -> "TigrinyaDFASpeller":
        """Build an in-memory speller directly from a word list (useful for unit tests)."""
        inst = cls(Path(":memory:"))
        is_final: List[bool] = [False]
        trans: List[Dict[str, int]] = [{}]
        for w in words:
            cur = 0
            for ch in w:
                nxt = trans[cur].get(ch)
                if nxt is None:
                    nxt = len(is_final)
                    is_final.append(False)
                    trans.append({})
                    trans[cur][ch] = nxt
                cur = nxt
            is_final[cur] = True
        inst._init_id = 0
        inst._is_final = is_final
        inst._trans = trans
        inst.freqs = dict(freqs or {})
        inst.meta = {"vocab_size": len(words), "dfa_states": len(is_final)}
        inst._loaded = True
        return inst

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        if not self.dfa_path.exists():
            raise FileNotFoundError(
                f"Compiled DFA cache not found at {self.dfa_path}. Run scripts/sync_dict.py first."
            )
        t0 = time.time()
        with gzip.open(self.dfa_path, "rb") as fh:
            payload = pickle.load(fh)
        self._init_id = payload["init_id"]
        self._is_final = payload["is_final"]
        self._trans = payload["trans"]
        self.freqs = payload.get("freqs", {})
        self.meta = payload.get("meta", {})
        self._loaded = True
        self.load_seconds = round(time.time() - t0, 3)

    def in_dfa(self, word: str) -> bool:
        self.ensure_loaded()
        cur = self._init_id
        trans = self._trans
        for ch in word:
            nxt = trans[cur].get(ch)
            if nxt is None:
                return False
            cur = nxt
        return self._is_final[cur]

    def is_correct(self, word: str, ignore_words: Optional[AbstractSet[str]] = None) -> bool:
        w = (word or "").strip()
        if not w or len(w) < 2 or not ETHIOPIC_WORD_RE.match(w):
            return True
        if ignore_words and (w in ignore_words or normalize_geez(w) in ignore_words):
            return True
        return self.in_dfa(w)

    def _beam_suggest(self, word: str, max_cost: float, max_pops: int, max_cands: int) -> Dict[str, float]:
        trans = self._trans
        is_final = self._is_final
        n = len(word)

        best_visited: Dict[Tuple[int, int], float] = {(self._init_id, 0): 0.0}
        found: Dict[str, float] = {}
        heap: List[Tuple[float, int, int, str]] = [(0.0, 0, self._init_id, "")]
        pops = 0

        while heap and pops < max_pops:
            cost, pos, st, txt = heapq.heappop(heap)
            if cost > max_cost:
                break
            if cost > best_visited.get((st, pos), 999.0):
                continue
            pops += 1

            if pos == n and is_final[st]:
                if txt not in found or cost < found[txt]:
                    found[txt] = cost
                if len(found) >= max_cands:
                    break

            tmap = trans[st]

            if pos < n:
                wch = word[pos]
                exact_nxt = tmap.get(wch)
                if exact_nxt is not None:
                    k = (exact_nxt, pos + 1)
                    if cost < best_visited.get(k, 999.0):
                        best_visited[k] = cost
                        heapq.heappush(heap, (cost, pos + 1, exact_nxt, txt + wch))

                for ach, anxt in tmap.items():
                    if ach == wch:
                        continue
                    nc = cost + geez_sub_cost(wch, ach)
                    if nc <= max_cost:
                        k = (anxt, pos + 1)
                        if nc < best_visited.get(k, 999.0):
                            best_visited[k] = nc
                            heapq.heappush(heap, (nc, pos + 1, anxt, txt + ach))

                del_cost = 0.6 if (pos > 0 and wch == word[pos - 1]) else 1.0
                nc = cost + del_cost
                if nc <= max_cost:
                    k = (st, pos + 1)
                    if nc < best_visited.get(k, 999.0):
                        best_visited[k] = nc
                        heapq.heappush(heap, (nc, pos + 1, st, txt))

                if pos + 1 < n and word[pos] != word[pos + 1]:
                    s1 = tmap.get(word[pos + 1])
                    if s1 is not None:
                        s2 = trans[s1].get(word[pos])
                        if s2 is not None:
                            nc = cost + 0.75
                            if nc <= max_cost:
                                k = (s2, pos + 2)
                                if nc < best_visited.get(k, 999.0):
                                    best_visited[k] = nc
                                    heapq.heappush(heap, (nc, pos + 2, s2, txt + word[pos + 1] + word[pos]))

            if cost + 1.0 <= max_cost:
                for ach, anxt in tmap.items():
                    nc = cost + 1.0
                    k = (anxt, pos)
                    if nc < best_visited.get(k, 999.0):
                        best_visited[k] = nc
                        heapq.heappush(heap, (nc, pos, anxt, txt + ach))

        return found

    def suggest(
        self,
        word: str,
        max_suggestions: int = 10,
        ignore_words: Optional[AbstractSet[str]] = None,
    ) -> List[str]:
        w = (word or "").strip()
        if not w or len(w) < 2 or not ETHIOPIC_WORD_RE.match(w):
            return []
        if ignore_words and (w in ignore_words or normalize_geez(w) in ignore_words):
            return []
        self.ensure_loaded()
        if self.in_dfa(w):
            return []

        candidates: Dict[str, float] = {}

        norm = normalize_geez(w)
        if norm != w and self.in_dfa(norm):
            candidates[norm] = 0.15
        for lv in labiovelar_variants(w):
            if self.in_dfa(lv) and lv not in candidates:
                candidates[lv] = 0.2

        pass1 = self._beam_suggest(w, max_cost=1.15, max_pops=12000, max_cands=max_suggestions * 4)
        for cand, ccost in pass1.items():
            if cand not in candidates or ccost < candidates[cand]:
                candidates[cand] = ccost

        if len(candidates) < 3:
            pass2 = self._beam_suggest(w, max_cost=2.0, max_pops=15000, max_cands=max_suggestions * 3)
            for cand, ccost in pass2.items():
                if cand not in candidates or ccost < candidates[cand]:
                    candidates[cand] = ccost

        # Also offer close matches from user's personalized ignore_words if any
        if ignore_words:
            for uw in ignore_words:
                if abs(len(uw) - len(w)) <= 1 and uw[:1] == w[:1] and uw not in candidates:
                    candidates[uw] = 1.25

        ranked = sorted(
            candidates.items(),
            key=lambda kv: (round(kv[1], 2), abs(len(kv[0]) - len(w)), -self.freqs.get(kv[0], 0), kv[0]),
        )
        return [cand for cand, _ in ranked[:max_suggestions]]
