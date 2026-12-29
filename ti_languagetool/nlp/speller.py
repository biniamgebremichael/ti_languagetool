"""Fast Tigrinya DFA spell checker backed by ti_pyfoma's minimized automaton."""

import gzip
import heapq
import math
import pickle
import time
from pathlib import Path
from typing import AbstractSet, Dict, List, Optional, Tuple

from .geez import ETHIOPIC_WORD_RE, geez_sub_cost, labiovelar_variants, normalize_geez

_PROCLITIC_PREPS = ("ን", "ብ")
_NOMINAL_ENCLITICS = ("ን", "ውን", "ስ", "ዶ")


def _load_misspelling_file(path: Path) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        wrong, rhs = line.split("=", 1)
        wrong = wrong.strip()
        sugs = [s.strip() for s in rhs.split("|") if s.strip()]
        if wrong and sugs:
            out[wrong] = sugs
    return out


class TigrinyaDFASpeller:
    """Exact O(|w|) DFA lookup + Tigrinya-tuned weighted edit-distance & misspelling-map suggestions."""

    def __init__(self, dfa_path: Path):
        self.dfa_path = dfa_path
        self._loaded = False
        self._init_id: int = 0
        self._is_final: List[bool] = []
        self._trans: List[Dict[str, int]] = []
        self.freqs: Dict[str, int] = {}
        self.meta: dict = {}
        self.common_misspellings: Dict[str, List[str]] = {}
        self.load_seconds: float = 0.0

    @classmethod
    def from_words(
        cls,
        words: List[str],
        freqs: Optional[Dict[str, int]] = None,
        common_misspellings: Optional[Dict[str, List[str]]] = None,
    ) -> "TigrinyaDFASpeller":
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
        inst.common_misspellings = dict(common_misspellings or {})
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

        data_dir = self.dfa_path.parent
        bp_path = data_dir / "broken_plurals.pkl.gz"
        if bp_path.exists():
            with gzip.open(bp_path, "rb") as fh:
                self.common_misspellings.update(pickle.load(fh))
        # Human-editable common_misspellings.txt overrides auto-generated entries
        self.common_misspellings.update(_load_misspelling_file(data_dir / "common_misspellings.txt"))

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

    def in_dfa_or_clitic(self, word: str) -> bool:
        """Accept exact DFA match or licensed proclitic+stem+enclitic (e.g. ን+ዝርግሐ+ን)."""
        if self.in_dfa(word):
            return True
        for pre in _PROCLITIC_PREPS:
            if not word.startswith(pre):
                continue
            for enc in _NOMINAL_ENCLITICS:
                if not word.endswith(enc):
                    continue
                stem = word[len(pre) : len(word) - len(enc)]
                if len(stem) >= 2 and self.in_dfa(pre + stem) and self.in_dfa(stem + enc):
                    return True
        return False

    def is_correct(self, word: str, ignore_words: Optional[AbstractSet[str]] = None) -> bool:
        w = (word or "").strip()
        if not w or len(w) < 2 or not ETHIOPIC_WORD_RE.match(w):
            return True
        if ignore_words and (w in ignore_words or normalize_geez(w) in ignore_words):
            return True
        return self.in_dfa_or_clitic(w)

    def _lookup_curated_misspellings(self, word: str) -> List[str]:
        """Match exact or clitic-wrapped forms against common_misspellings / broken_plurals."""
        if not self.common_misspellings:
            return []
        norm = normalize_geez(word)
        for key in (word, norm):
            if key in self.common_misspellings:
                return list(self.common_misspellings[key])

        results: List[str] = []
        seen = set()
        for pre in ("", *_PROCLITIC_PREPS):
            if pre and not norm.startswith(pre):
                continue
            for enc in ("", *_NOMINAL_ENCLITICS):
                if enc and not norm.endswith(enc):
                    continue
                if not pre and not enc:
                    continue
                stem = norm[len(pre) : len(norm) - len(enc)]
                if len(stem) < 2:
                    continue
                hits = self.common_misspellings.get(stem)
                if hits:
                    for h in hits:
                        wrapped = f"{pre}{h}{enc}"
                        if wrapped not in seen:
                            seen.add(wrapped)
                            results.append(wrapped)
        return results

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

                # Substitutions: vowel order (0.20), Fidel confusable (0.20), other consonant (1.15)
                for ach, anxt in tmap.items():
                    if ach == wch:
                        continue
                    nc = cost + geez_sub_cost(wch, ach)
                    if nc <= max_cost:
                        k = (anxt, pos + 1)
                        if nc < best_visited.get(k, 999.0):
                            best_visited[k] = nc
                            heapq.heappush(heap, (nc, pos + 1, anxt, txt + ach))

                # Deletion of extra / repeated character
                del_cost = 0.45 if (pos > 0 and wch == word[pos - 1]) else 0.85
                nc = cost + del_cost
                if nc <= max_cost:
                    k = (st, pos + 1)
                    if nc < best_visited.get(k, 999.0):
                        best_visited[k] = nc
                        heapq.heappush(heap, (nc, pos + 1, st, txt))

                # Adjacent transposition (reordered characters)
                if pos + 1 < n and word[pos] != word[pos + 1]:
                    s1 = tmap.get(word[pos + 1])
                    if s1 is not None:
                        s2 = trans[s1].get(word[pos])
                        if s2 is not None:
                            nc = cost + 0.55
                            if nc <= max_cost:
                                k = (s2, pos + 2)
                                if nc < best_visited.get(k, 999.0):
                                    best_visited[k] = nc
                                    heapq.heappush(heap, (nc, pos + 2, s2, txt + word[pos + 1] + word[pos]))

            # Insertion (missing character)
            if cost + 0.85 <= max_cost:
                for ach, anxt in tmap.items():
                    nc = cost + 0.85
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
        if self.in_dfa_or_clitic(w):
            return []

        candidates: Dict[str, float] = {}

        # 0. Curated common misspellings & broken plurals (including clitic-wrapped forms)
        curated = self._lookup_curated_misspellings(w)
        for idx, csug in enumerate(curated):
            candidates[csug] = 0.05 + idx * 0.01

        # 1. Orthographic & labiovelar normalizations
        norm = normalize_geez(w)
        if norm != w and self.in_dfa_or_clitic(norm):
            candidates.setdefault(norm, 0.15)
        for lv in labiovelar_variants(w):
            if self.in_dfa_or_clitic(lv) and lv not in candidates:
                candidates[lv] = 0.18

        # 2. Tigrinya-tuned DFA beam search (vowel/confusable/transposition/missing-char prioritized)
        pass1 = self._beam_suggest(w, max_cost=1.25, max_pops=25000, max_cands=max_suggestions * 5)
        for cand, ccost in pass1.items():
            if cand not in candidates or ccost < candidates[cand]:
                candidates[cand] = ccost

        if len(candidates) < 5:
            pass2 = self._beam_suggest(w, max_cost=2.15, max_pops=35000, max_cands=max_suggestions * 4)
            for cand, ccost in pass2.items():
                if cand not in candidates or ccost < candidates[cand]:
                    candidates[cand] = ccost

        # 3. Clitic-stripped beam fallback when direct search had few close matches
        if len(candidates) < 3:
            for pre in ("", *_PROCLITIC_PREPS):
                if pre and not norm.startswith(pre):
                    continue
                for enc in ("", *_NOMINAL_ENCLITICS):
                    if enc and not norm.endswith(enc):
                        continue
                    if not pre and not enc:
                        continue
                    stem = norm[len(pre) : len(norm) - len(enc)]
                    if len(stem) < 3:
                        continue
                    stem_hits = self._beam_suggest(stem, max_cost=0.95, max_pops=12000, max_cands=8)
                    for sc, scost in stem_hits.items():
                        wrapped = f"{pre}{sc}{enc}"
                        adj = scost + 0.25
                        if wrapped not in candidates or adj < candidates[wrapped]:
                            candidates[wrapped] = adj

        if ignore_words:
            for uw in ignore_words:
                if abs(len(uw) - len(w)) <= 1 and uw[:1] == w[:1] and uw not in candidates:
                    candidates[uw] = 1.25

        def _rank_key(item: Tuple[str, float]) -> Tuple[float, int, int, str]:
            cand, cost = item
            freq = self.freqs.get(cand, 0)
            # Curated overrides stay strictly first; frequency breaks & nudges close ties
            if cost < 0.20:
                score = round(cost, 3)
            else:
                score = round(cost - 0.04 * math.log10(1 + freq), 3)
            return (score, abs(len(cand) - len(w)), -freq, cand)

        ranked = sorted(candidates.items(), key=_rank_key)
        return [cand for cand, _ in ranked[:max_suggestions]]
