"""Fast Tigrinya DFA spell checker backed by ti_pyfoma's minimized automaton."""

import gzip
import heapq
import math
import pickle
import time
from functools import lru_cache
from pathlib import Path
from typing import AbstractSet, Callable, Dict, List, Optional, Set, Tuple

from .clitics import ALLOWED_ENCLITICS, split_apostrophe_token
from .geez import (
    ETHIOPIC_WORD_RE,
    LOW_COST_SUB_NEIGHBORS,
    LOW_COST_SUB_SETS,
    geez_sub_cost,
    labiovelar_variants,
    normalize_geez,
)

_PROCLITIC_PREPS = ("ን", "ብ")
_NOMINAL_ENCLITICS = ("ን", "ውን", "ስ", "ዶ")
_ALL_STRIPPABLE_ENCLITICS = tuple(dict.fromkeys((*_NOMINAL_ENCLITICS, *ALLOWED_ENCLITICS)))

FLAG_E = 1  # Enclitics (-ን, -ውን, -ስ, -ዶ)
FLAG_P = 2  # Bound nominal prepositions (ን-, ብ-)
FLAG_Z = 4  # Verb relative prefix (ዝ-)
FLAG_A = 8  # Verb negative circumfix (ኣይ-...-ን)


def _geez_edit_distance(a: str, b: str) -> float:
    """Weighted Levenshtein distance for comparing short candidate lists (e.g. ignore_words)."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 2:
        return 99.0
    dp = [[0.0] * (lb + 1) for _ in range(la + 1)]
    for i in range(1, la + 1):
        dp[i][0] = i * 0.85
    for j in range(1, lb + 1):
        dp[0][j] = j * 0.85
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            sub = geez_sub_cost(a[i - 1], b[j - 1])
            dp[i][j] = min(
                dp[i - 1][j] + 0.85,
                dp[i][j - 1] + 0.85,
                dp[i - 1][j - 1] + sub,
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                dp[i][j] = min(dp[i][j], dp[i - 2][j - 2] + 0.55)
    return dp[la][lb]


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

    def __init__(self, dfa_path: Path, is_nominal_fn: Optional[Callable[[str], bool]] = None):
        self.dfa_path = dfa_path
        self.is_nominal_fn = is_nominal_fn
        self._loaded = False
        self._init_id: int = 0
        self._is_final: List[bool] = []
        self._trans: List[Dict[str, int]] = []
        self.stem_flags: Dict[str, int] = {}
        self.freqs: Dict[str, int] = {}
        self.meta: dict = {}
        self.common_misspellings: Dict[str, List[str]] = {}
        self._curated_targets: Set[str] = set()
        self.load_seconds: float = 0.0
        self._suggest_cached = lru_cache(maxsize=4096)(self._suggest_with_costs_uncached)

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
        inst.stem_flags = {}
        inst.freqs = dict(freqs or {})
        inst.common_misspellings = dict(common_misspellings or {})
        inst._curated_targets = {s for sugs in inst.common_misspellings.values() for s in sugs if " " not in s}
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
        self.stem_flags = payload.get("stem_flags", {})
        self.freqs = payload.get("freqs", {})
        self.meta = payload.get("meta", {})

        data_dir = self.dfa_path.parent
        bp_path = data_dir / "broken_plurals.pkl.gz"
        if bp_path.exists():
            with gzip.open(bp_path, "rb") as fh:
                self.common_misspellings.update(pickle.load(fh))
        # Human-editable common_misspellings.txt overrides auto-generated entries
        self.common_misspellings.update(_load_misspelling_file(data_dir / "common_misspellings.txt"))
        self._curated_targets = {
            s for sugs in self.common_misspellings.values() for s in sugs if " " not in s
        }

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

    def _in_dfa_or_nominal_clitic(self, word: str) -> bool:
        """Accept exact DFA word or licensed affix+stem (via stem_flags or pos fallback)."""
        if not word or not ETHIOPIC_WORD_RE.match(word):
            return False
        if self.in_dfa(word):
            return True

        if self.stem_flags:
            # Verb circumfix ኣይ-...-ን (FLAG_A)
            if len(word) >= 5 and word.startswith("ኣይ") and word.endswith("ን"):
                stem = word[2:-1]
                if (self.stem_flags.get(stem, 0) & FLAG_A) and self.in_dfa(stem):
                    return True
            # Verb relative prefix ዝ- (FLAG_Z)
            if len(word) >= 3 and word.startswith("ዝ"):
                stem = word[1:]
                if (self.stem_flags.get(stem, 0) & FLAG_Z) and self.in_dfa(stem):
                    return True
            # Nominal proclitic (FLAG_P) + stem + enclitic (FLAG_E)
            for pre in ("", *_PROCLITIC_PREPS):
                if pre and not word.startswith(pre):
                    continue
                for enc in ("", *_NOMINAL_ENCLITICS):
                    if enc and not word.endswith(enc):
                        continue
                    if not pre and not enc:
                        continue
                    stem = word[len(pre) : len(word) - len(enc)]
                    if len(stem) < 2 or not self.in_dfa(stem):
                        continue
                    if stem in self._curated_targets:
                        return True
                    fl = self.stem_flags.get(stem, 0)
                    if enc and not ((fl & FLAG_E) or self.in_dfa(stem + enc)):
                        continue
                    if pre and not (fl & FLAG_P):
                        if not (enc and self.in_dfa(pre + stem)):
                            continue
                    return True
            return False

        for pre in ("", *_PROCLITIC_PREPS):
            if pre and not word.startswith(pre):
                continue
            for enc in ("", *_NOMINAL_ENCLITICS):
                if enc and not word.endswith(enc):
                    continue
                if not pre and not enc:
                    continue
                stem = word[len(pre) : len(word) - len(enc)]
                if len(stem) < 2:
                    continue
                if stem in self._curated_targets and self.in_dfa(stem):
                    return True
                if pre and enc and self.in_dfa(pre + stem) and self.in_dfa(stem + enc):
                    return True
                if (
                    self.in_dfa(stem)
                    and self.is_nominal_fn is not None
                    and self.is_nominal_fn(stem)
                    and (not enc or self.in_dfa(stem + enc))
                ):
                    return True
        return False

    def in_dfa_or_clitic(self, word: str) -> bool:
        """Accept exact DFA match, nominal clitics, or allowed enclitics (e.g. ክሓቱውን, ክሓቱ'ውን)."""
        parts = split_apostrophe_token(word)
        if parts is not None:
            left, tail = parts
            if left and tail in ALLOWED_ENCLITICS and len(left) >= 2:
                return self._in_dfa_or_nominal_clitic(left)
            return False

        if self._in_dfa_or_nominal_clitic(word):
            return True

        for enc in ALLOWED_ENCLITICS:
            if word.endswith(enc):
                base = word[: -len(enc)]
                if len(base) >= 2 and self._in_dfa_or_nominal_clitic(base):
                    return True
        return False

    def is_correct(self, word: str, ignore_words: Optional[AbstractSet[str]] = None) -> bool:
        w = (word or "").strip()
        if not w or len(w) < 2:
            return True
        parts = split_apostrophe_token(w)
        if parts is None and not ETHIOPIC_WORD_RE.match(w):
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
            for enc in ("", *_ALL_STRIPPABLE_ENCLITICS):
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

    def _beam_suggest(
        self,
        word: str,
        max_cost: float,
        max_pops: int,
        max_cands: int,
        stop_after: Optional[int] = None,
    ) -> Dict[str, float]:
        trans = self._trans
        is_final = self._is_final
        n = len(word)
        stride = n + 1

        heappop = heapq.heappop
        heappush = heapq.heappush
        best_visited: Dict[int, float] = {self._init_id * stride: 0.0}
        best_get = best_visited.get
        found: Dict[str, float] = {}
        heap: List[Tuple[float, int, int, str]] = [(0.0, 0, self._init_id, "")]
        pops = 0

        low_sets = LOW_COST_SUB_SETS
        low_neighbors_map = LOW_COST_SUB_NEIGHBORS
        empty_fs: frozenset = frozenset()

        while heap and pops < max_pops:
            cost, pos, st, txt = heappop(heap)
            if cost > max_cost:
                break
            if cost > best_get(st * stride + pos, 999.0):
                continue
            pops += 1

            if pos == n and is_final[st]:
                if txt not in found or cost < found[txt]:
                    found[txt] = cost
                if len(found) >= max_cands:
                    break
                if stop_after is not None and len(found) >= stop_after:
                    # Dijkstra pops in non-decreasing cost order: finish ties at this cost tier then stop
                    if cost + 0.01 < max_cost:
                        max_cost = cost + 0.01

            tmap = trans[st]
            if not tmap:
                if pos < n:
                    del_cost = 0.45 if (pos > 0 and word[pos] == word[pos - 1]) else 0.85
                    nc = cost + del_cost
                    if nc <= max_cost:
                        k = st * stride + pos + 1
                        if nc < best_get(k, 999.0):
                            best_visited[k] = nc
                            heappush(heap, (nc, pos + 1, st, txt))
                continue

            if pos < n:
                wch = word[pos]
                tmap_get = tmap.get
                exact_nxt = tmap_get(wch)
                if exact_nxt is not None:
                    k = exact_nxt * stride + pos + 1
                    if cost < best_get(k, 999.0):
                        best_visited[k] = cost
                        heappush(heap, (cost, pos + 1, exact_nxt, txt + wch))

                # Substitutions: vowel order (0.20), Fidel confusable (0.20), other consonant (1.15)
                if cost + 1.15 <= max_cost:
                    low_set = low_sets.get(wch, empty_fs)
                    nc_low = cost + 0.20
                    nc_high = cost + 1.15
                    next_pos = pos + 1
                    for ach, anxt in tmap.items():
                        if ach == wch:
                            continue
                        nc = nc_low if ach in low_set else nc_high
                        k = anxt * stride + next_pos
                        if nc < best_get(k, 999.0):
                            best_visited[k] = nc
                            heappush(heap, (nc, next_pos, anxt, txt + ach))
                elif cost + 0.20 <= max_cost:
                    nc_low = cost + 0.20
                    next_pos = pos + 1
                    low_neighbors = low_neighbors_map.get(wch, ())
                    if low_neighbors:
                        if len(tmap) <= len(low_neighbors):
                            low_set = low_sets.get(wch, empty_fs)
                            for ach, anxt in tmap.items():
                                if ach in low_set:
                                    k = anxt * stride + next_pos
                                    if nc_low < best_get(k, 999.0):
                                        best_visited[k] = nc_low
                                        heappush(heap, (nc_low, next_pos, anxt, txt + ach))
                        else:
                            for ach in low_neighbors:
                                anxt = tmap_get(ach)
                                if anxt is not None:
                                    k = anxt * stride + next_pos
                                    if nc_low < best_get(k, 999.0):
                                        best_visited[k] = nc_low
                                        heappush(heap, (nc_low, next_pos, anxt, txt + ach))

                # Deletion of extra / repeated character
                if cost + 0.45 <= max_cost:
                    del_cost = 0.45 if (pos > 0 and wch == word[pos - 1]) else 0.85
                    nc = cost + del_cost
                    if nc <= max_cost:
                        k = st * stride + pos + 1
                        if nc < best_get(k, 999.0):
                            best_visited[k] = nc
                            heappush(heap, (nc, pos + 1, st, txt))

                # Adjacent transposition (reordered characters)
                if cost + 0.55 <= max_cost and pos + 1 < n and wch != word[pos + 1]:
                    s1 = tmap_get(word[pos + 1])
                    if s1 is not None:
                        s2 = trans[s1].get(wch)
                        if s2 is not None:
                            nc = cost + 0.55
                            k = s2 * stride + pos + 2
                            if nc < best_get(k, 999.0):
                                best_visited[k] = nc
                                heappush(heap, (nc, pos + 2, s2, txt + word[pos + 1] + wch))

            # Insertion (missing character)
            nc_ins = cost + 0.85
            if nc_ins <= max_cost:
                for ach, anxt in tmap.items():
                    k = anxt * stride + pos
                    if nc_ins < best_get(k, 999.0):
                        best_visited[k] = nc_ins
                        heappush(heap, (nc_ins, pos, anxt, txt + ach))

        return found

    def suggest(
        self,
        word: str,
        max_suggestions: int = 10,
        ignore_words: Optional[AbstractSet[str]] = None,
    ) -> List[str]:
        return [
            cand
            for cand, _ in self.suggest_with_costs(
                word,
                max_suggestions=max_suggestions,
                ignore_words=ignore_words,
            )
        ]

    def suggest_with_costs(
        self,
        word: str,
        max_suggestions: int = 10,
        ignore_words: Optional[AbstractSet[str]] = None,
    ) -> List[Tuple[str, float]]:
        w = (word or "").strip()
        if not w or len(w) < 2:
            return []
        if not ignore_words:
            ignore_key = frozenset()
        elif isinstance(ignore_words, frozenset):
            ignore_key = ignore_words
        else:
            ignore_key = frozenset(ignore_words)
        return list(self._suggest_cached(w, max_suggestions, ignore_key))

    def _suggest_with_costs_uncached(
        self,
        w: str,
        max_suggestions: int,
        ignore_words: frozenset,
    ) -> Tuple[Tuple[str, float], ...]:
        if ignore_words and (w in ignore_words or normalize_geez(w) in ignore_words):
            return ()
        self.ensure_loaded()
        if self.in_dfa_or_clitic(w):
            return ()

        parts = split_apostrophe_token(w)
        if parts is not None:
            left, tail = parts
            if left and tail in ALLOWED_ENCLITICS and len(left) >= 2:
                # Suggest without apostrophe (e.g. ክሓቱውን rather than ክሓቱ'ውን)
                return tuple(
                    (f"{s}{tail}", c)
                    for s, c in self.suggest_with_costs(
                        left, max_suggestions=max_suggestions, ignore_words=ignore_words
                    )
                    if self.is_correct(f"{s}{tail}", ignore_words=ignore_words)
                )
            return ()

        if not ETHIOPIC_WORD_RE.match(w):
            return ()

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
        pass1 = self._beam_suggest(
            w,
            max_cost=1.25,
            max_pops=6000,
            max_cands=max_suggestions * 2,
            stop_after=max_suggestions,
        )
        for cand, ccost in pass1.items():
            if cand not in candidates or ccost < candidates[cand]:
                candidates[cand] = ccost

        if not candidates:
            pass2 = self._beam_suggest(
                w,
                max_cost=2.05,
                max_pops=2500,
                max_cands=max_suggestions,
                stop_after=min(5, max_suggestions),
            )
            for cand, ccost in pass2.items():
                if cand not in candidates or ccost < candidates[cand]:
                    candidates[cand] = ccost

        # 3. Guided clitic-aware DFA suggestions (only strip affixes present on `norm`)
        if len(candidates) < 2:
            matched_prefixes = [pre for pre in (*_PROCLITIC_PREPS, "ዝ", "ኣይ") if norm.startswith(pre)]
            matched_suffixes = [enc for enc in _ALL_STRIPPABLE_ENCLITICS if norm.endswith(enc)]
            affix_pairs: List[Tuple[str, str]] = []
            for pre in ("", *matched_prefixes):
                for enc in ("", *matched_suffixes):
                    if pre or enc:
                        affix_pairs.append((pre, enc))
            for pre, enc in affix_pairs:
                stem = norm[len(pre) : len(norm) - len(enc)]
                if len(stem) < 2:
                    continue
                stem_hits = self._beam_suggest(stem, max_cost=1.0, max_pops=2000, max_cands=6, stop_after=4)
                for sc, scost in stem_hits.items():
                    wrapped = f"{pre}{sc}{enc}"
                    if wrapped == w or not self.in_dfa_or_clitic(wrapped):
                        continue
                    adj = scost + 0.02
                    if wrapped not in candidates or adj < candidates[wrapped]:
                        candidates[wrapped] = adj

        if ignore_words:
            for uw in ignore_words:
                if uw == w or uw in candidates or abs(len(uw) - len(w)) > 2:
                    continue
                dist = _geez_edit_distance(w, uw)
                if dist <= 1.25:
                    candidates[uw] = dist

        def _rank_key(item: Tuple[str, float]) -> Tuple[float, int, int, int, str]:
            cand, cost = item
            # Rank purely by phonological/edit cost, length closeness, and morphological simplicity
            clitic_penalty = 1 if (cand.endswith(("ውን", "ስ", "ዶ")) and not norm.endswith(("ውን", "ስ", "ዶ"))) else 0
            return (round(cost, 3), abs(len(cand) - len(w)), clitic_penalty, len(cand), cand)

        def _is_valid_suggestion(cand: str) -> bool:
            if " " in cand:
                return all(self.is_correct(part, ignore_words=ignore_words) for part in cand.split())
            return self.is_correct(cand, ignore_words=ignore_words)

        ranked = sorted(candidates.items(), key=_rank_key)
        return tuple((cand, cost) for cand, cost in ranked if _is_valid_suggestion(cand))[:max_suggestions]
