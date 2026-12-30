"""
Sync Tigrinya dictionary, frequencies, and multi-tag POS lexicon from
D:\\projects\\github\\ti_pyfoma into fast-loading binary caches under data/.

Supports two sources automatically:
  1. build/spell_dict.fst (if present and pyfoma is installed)
  2. exports/languagetool/ti_ER_words.txt + ti_ER_wordlist.xml (default; builds a
     minimized DAFSA directly via Daciuk's sorted-word incremental algorithm in ~15s)

Usage:
    python scripts/sync_dict.py
"""

import argparse
import gzip
import importlib.util
import json
import pickle
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

DEFAULT_PYFOMA_DIR = Path(r"D:\projects\github\ti_pyfoma")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

POS_TO_LT_TAG: Dict[str, str] = {
    "V": "VB",
    "N": "NN",
    "ADJ": "JJ",
    "ADV": "RB",
    "CLOSED": "CC",
    "ADP": "IN",
    "ADPCONJ": "IN",
    "SCONJ": "CC",
    "CCONJ": "CC",
    "PART": "RP",
    "DET": "DT",
    "PRON": "PRP",
}

TIR_NORM_MAP = {
    "ኅ": "ሀ", "ኁ": "ሁ", "ኂ": "ሂ", "ኃ": "ሃ", "ኄ": "ሄ", "ኅ": "ህ", "ኆ": "ሆ",
    "ሠ": "ሰ", "ሡ": "ሱ", "ሢ": "ሲ", "ሣ": "ሳ", "ሤ": "ሴ", "ሥ": "ስ", "ሦ": "ሶ", "ሧ": "ሷ",
    "ፀ": "ጸ", "ፁ": "ጹ", "ፂ": "ጺ", "ፃ": "ጻ", "ፄ": "ጼ", "ፅ": "ጽ", "ፆ": "ጾ",
    "’": "'",
    "‘": "'",
}
_NORM_TRANS = str.maketrans(TIR_NORM_MAP)
_XML_WORD_RE = re.compile(r'<w f="(\d+)"[^>]*>([^<]+)</w>')


def normalize_geez(text: str) -> str:
    return text.strip().translate(_NORM_TRANS) if text else ""


def extract_dfa_from_pyfoma(fst_path: Path) -> Tuple[int, List[bool], List[Dict[str, int]]]:
    from pyfoma import FST

    fst = FST.load(str(fst_path))
    states_list = list(fst.states)
    state_to_idx = {st: i for i, st in enumerate(states_list)}
    n_states = len(states_list)
    is_final = [False] * n_states
    trans: List[Dict[str, int]] = [{} for _ in range(n_states)]
    init_id = state_to_idx[fst.initialstate]

    for i, st in enumerate(states_list):
        if st in fst.finalstates:
            is_final[i] = True
        tmap = trans[i]
        for lbl, tset in st.transitions.items():
            if lbl and lbl[0] and tset:
                tr = next(iter(tset))
                tmap[lbl[0]] = state_to_idx[tr.targetstate]

    return init_id, is_final, trans


def build_minimized_dafsa(sorted_words: Iterable[str]) -> Tuple[int, List[bool], List[Dict[str, int]]]:
    """
    Build a minimal Deterministic Acyclic Finite State Automaton (DAFSA / minimal DFA)
    from lexicographically sorted words using Daciuk et al. (2000) incremental construction.
    """
    register: Dict[Tuple[bool, Tuple[Tuple[str, int], ...]], int] = {}
    is_final: List[bool] = [False]
    trans: List[Dict[str, int]] = [{}]
    # Unchecked right-most path stack of [state_id, last_char]
    # We keep mutable state nodes only for the current active prefix, then freeze into register.
    node_final: List[bool] = [False]
    node_edges: List[List[Tuple[str, int]]] = [[]]
    # Active chain: list of (node_idx, incoming_char)
    # Wait: using explicit mutable list of dicts on active prefix for simplicity & speed
    active_final: List[bool] = [False]
    active_trans: List[Dict[str, int]] = [{}]
    prev_word = ""

    def freeze_node(final_flag: bool, edges_map: Dict[str, int]) -> int:
        sig = (final_flag, tuple(sorted(edges_map.items())))
        existing = register.get(sig)
        if existing is not None:
            return existing
        sid = len(is_final)
        is_final.append(final_flag)
        trans.append(edges_map)
        register[sig] = sid
        return sid

    def replace_or_register(keep_depth: int) -> None:
        while len(active_trans) - 1 > keep_depth:
            ch_parent_idx = len(active_trans) - 2
            child_final = active_final.pop()
            child_map = active_trans.pop()
            # Find the transition label from parent to this child (stored as -1 sentinel)
            parent_map = active_trans[ch_parent_idx]
            last_char = None
            for k, v in parent_map.items():
                if v == -1:
                    last_char = k
                    break
            frozen_id = freeze_node(child_final, child_map)
            if last_char is not None:
                parent_map[last_char] = frozen_id

    for w in sorted_words:
        if not w or w == prev_word:
            continue
        # Longest common prefix with prev_word
        lcp = 0
        max_l = min(len(prev_word), len(w))
        while lcp < max_l and prev_word[lcp] == w[lcp]:
            lcp += 1

        replace_or_register(lcp)

        for ch in w[lcp:]:
            active_trans[-1][ch] = -1
            active_final.append(False)
            active_trans.append({})

        active_final[-1] = True
        prev_word = w

    replace_or_register(0)
    # Freeze root into state 0
    is_final[0] = active_final[0]
    trans[0] = active_trans[0]
    del node_final, node_edges
    return 0, is_final, trans


def load_frequencies(pyfoma_dir: Path) -> Dict[str, int]:
    freqs: Dict[str, int] = {}
    freq_json = pyfoma_dir / "build" / "spell_freq.json"
    if freq_json.exists():
        return json.loads(freq_json.read_text(encoding="utf-8"))

    xml_path = pyfoma_dir / "exports" / "languagetool" / "ti_ER_wordlist.xml"
    if xml_path.exists():
        with xml_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                m = _XML_WORD_RE.search(line)
                if m:
                    fq = int(m.group(1))
                    if fq > 1:
                        freqs[m.group(2)] = fq
    score_path = pyfoma_dir / "data" / "ti_score.txt"
    if score_path.exists():
        with score_path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                parts = raw.rstrip("\r\n").split("\t")
                if len(parts) >= 2:
                    try:
                        fq = int(parts[1])
                    except ValueError:
                        continue
                    w = normalize_geez(parts[0])
                    if w and fq > freqs.get(w, 0):
                        freqs[w] = fq
    return freqs


def build_multi_pos_lexicon(pyfoma_dir: Path) -> Dict[str, List[Tuple[str, str]]]:
    """Build multi-tag surface -> [(lemma, pos), ...] index from ti_pyfoma artifacts."""
    lex: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    seen: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)

    def add_tag(word: str, lemma: str, pos: str) -> None:
        w = normalize_geez(word)
        lem = normalize_geez(lemma) or w
        if not w or not pos:
            return
        pair = (lem, pos)
        if pair not in seen[w]:
            seen[w].add(pair)
            lex[w].append(pair)

    srf_path = pyfoma_dir / "data" / "lex" / "words1.srf"
    if srf_path.exists():
        with srf_path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    raw_pos = parts[-1].strip()
                    lt_pos = POS_TO_LT_TAG.get(raw_pos, "CC")
                    lem = parts[1].replace("/", "") if len(parts) >= 3 else parts[0]
                    add_tag(parts[0], lem, lt_pos)

    headword_pos: Dict[str, str] = {}
    rc_path = pyfoma_dir / "data" / "root_constraints.jsonl"
    if rc_path.exists():
        with rc_path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                rec = json.loads(line)
                lem = normalize_geez(rec.get("lemma", ""))
                pos = POS_TO_LT_TAG.get(rec.get("pos", "N"), "NN")
                if lem:
                    headword_pos[lem] = pos
                    add_tag(lem, lem, pos)

    dic_path = pyfoma_dir / "exports" / "languagetool" / "ti_ER.dic"
    if dic_path.exists():
        with dic_path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                parts = raw.rstrip("\r\n").split("\t")
                if len(parts) >= 3:
                    add_tag(parts[0], parts[1], parts[2])

    derived_path = pyfoma_dir / "data" / "ti_derived.txt"
    if derived_path.exists():
        with derived_path.open("r", encoding="utf-8") as fh:
            fh.readline()
            for raw in fh:
                parts = raw.rstrip("\r\n").split("\t")
                if not parts:
                    continue
                lem = normalize_geez(parts[0])
                tag = headword_pos.get(lem, "NN")
                if len(parts) >= 3 and parts[2]:
                    for dw in parts[2].split(","):
                        dw = dw.strip()
                        if dw:
                            add_tag(dw, lem, tag)

    return dict(lex)


def ethiopic_order(ch: str) -> int:
    code = ord(ch)
    if 0x1200 <= code <= 0x1357:
        return (code - 0x1200) % 8
    return -1


def with_order(stem: str, target_order: int) -> str:
    if not stem:
        return stem
    code = ord(stem[-1])
    if 0x1200 <= code <= 0x1357:
        base = code - ((code - 0x1200) % 8)
        order = (code - 0x1200) % 8
        if order < 7:
            return stem[:-1] + chr(base + target_order)
    return stem


def _in_dfa(init_id: int, is_final: List[bool], trans: List[Dict[str, int]], word: str) -> bool:
    cur = init_id
    for ch in word:
        nxt = trans[cur].get(ch)
        if nxt is None:
            return False
        cur = nxt
    return is_final[cur]


def build_broken_plural_misspellings(
    pyfoma_dir: Path,
    init_id: int,
    is_final: List[bool],
    trans: List[Dict[str, int]],
) -> Dict[str, List[str]]:
    """Map blocked over-regularized plurals (e.g. ድሙታት, መጽሓፍታት) to accepted broken plurals."""
    out: Dict[str, List[str]] = {}
    rc_path = pyfoma_dir / "data" / "root_constraints.jsonl"
    if not rc_path.exists():
        return out

    with rc_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("pos") not in ("N", "ADJ"):
                continue
            lemma = normalize_geez(rec.get("lemma", ""))
            if not lemma or len(lemma) < 2:
                continue
            sc = rec.get("slot_constraints", {})
            broken = [normalize_geez(x) for x in (sc.get("accepted_broken_plurals") or []) if x]
            if not broken:
                continue
            allowed = set(sc.get("allowed_plural_rules") or [])
            if "NOUNPLURAL_tat" in allowed or "NOUNPLURAL_I_tat" in allowed:
                continue

            lo = ethiopic_order(lemma[-1])
            naive_cands = {lemma + "ታት"}
            if lo in (0, 2):
                naive_cands.add(with_order(lemma, 5) + "ታት")
            if lo == 5:
                naive_cands.add(with_order(lemma, 3) + "ት")
            else:
                naive_cands.add(lemma + "ኣት")

            for bad in naive_cands:
                if not _in_dfa(init_id, is_final, trans, bad):
                    out[bad] = broken
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Sync ti_pyfoma artifacts to ti_languagetool/data")
    ap.add_argument("--pyfoma-dir", type=Path, default=DEFAULT_PYFOMA_DIR, help="Path to ti_pyfoma repo")
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR, help="Output data directory")
    args = ap.parse_args()

    t0 = time.time()
    pyfoma_dir: Path = args.pyfoma_dir
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    fst_path = pyfoma_dir / "build" / "spell_dict.fst"
    stems_tsv = pyfoma_dir / "exports" / "languagetool" / "ti_stems.tsv"
    words_txt = pyfoma_dir / "exports" / "languagetool" / "ti_ER_words.txt"
    has_pyfoma = importlib.util.find_spec("pyfoma") is not None

    flag_bits = {"E": 1, "P": 2, "Z": 4, "A": 8}
    stem_flags: Dict[str, int] = {}
    stem_pos: Dict[str, List[Tuple[str, str]]] = {}

    if stems_tsv.exists():
        print(f"1. Building minimized stem DAFSA from {stems_tsv}...", flush=True)
        stems: List[str] = []
        with stems_tsv.open("r", encoding="utf-8") as fh:
            for raw in fh:
                parts = raw.rstrip("\r\n").split("\t")
                if not parts or not parts[0]:
                    continue
                st = parts[0]
                fl_str = parts[1] if len(parts) >= 2 else ""
                pos_str = parts[2] if len(parts) >= 3 else ""
                stems.append(st)
                if fl_str:
                    mask = 0
                    for ch in fl_str:
                        mask |= flag_bits.get(ch, 0)
                    if mask:
                        stem_flags[st] = mask
                if pos_str and ":" in pos_str:
                    pairs: List[Tuple[str, str]] = []
                    for item in pos_str.split("|"):
                        if ":" in item:
                            lem, tag = item.rsplit(":", 1)
                            pairs.append((lem, tag))
                    if pairs:
                        stem_pos[st] = pairs
        stems.sort()
        word_count = len(stems)
        t_dafsa = time.time()
        init_id, is_final, trans = build_minimized_dafsa(stems)
        arc_count = sum(len(m) for m in trans)
        print(
            f"   Minimized stem DAFSA in {time.time() - t_dafsa:.2f}s: "
            f"stems={word_count:,}, flagged={len(stem_flags):,}, pos_stems={len(stem_pos):,}, "
            f"states={len(is_final):,}, arcs={arc_count:,}",
            flush=True,
        )
    elif fst_path.exists() and has_pyfoma:
        print(f"1. Extracting DFA from {fst_path}...", flush=True)
        init_id, is_final, trans = extract_dfa_from_pyfoma(fst_path)
        word_count = None
    elif words_txt.exists():
        print(f"1. Building minimized DAFSA from {words_txt}...", flush=True)
        words = sorted({line.strip() for line in words_txt.read_text(encoding="utf-8").splitlines() if line.strip()})
        word_count = len(words)
        t_dafsa = time.time()
        init_id, is_final, trans = build_minimized_dafsa(words)
        arc_count = sum(len(m) for m in trans)
        print(
            f"   Minimized DAFSA in {time.time() - t_dafsa:.2f}s: "
            f"words={word_count:,}, states={len(is_final):,}, arcs={arc_count:,}",
            flush=True,
        )
    else:
        raise FileNotFoundError(f"Neither {stems_tsv}, {fst_path}, nor {words_txt} found.")

    print("2. Writing frequency-free DFA cache...", flush=True)
    meta_path = pyfoma_dir / "build" / "spell_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if word_count is not None:
        meta["stem_count"] = word_count
    meta["dfa_states"] = len(is_final)
    meta["dfa_arcs"] = sum(len(m) for m in trans)
    meta["stem_flags_enabled"] = bool(stem_flags)
    meta["pos_source"] = "ti_stems.tsv" if stem_pos else "legacy"
    meta["synced_from"] = str(pyfoma_dir)
    meta["synced_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    dfa_out = out_dir / "dfa.pkl.gz"
    with gzip.open(dfa_out, "wb", compresslevel=5) as fh:
        pickle.dump(
            {
                "init_id": init_id,
                "is_final": is_final,
                "trans": trans,
                "stem_flags": stem_flags,
                "freqs": {},
                "meta": meta,
            },
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    print(f"   Wrote {dfa_out} ({dfa_out.stat().st_size / 1_048_576:.2f} MB)", flush=True)

    print("3. Building multi-tag POS lexicon from rule-derived tags...", flush=True)
    if stem_pos:
        pos_sets: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
        enclitics = ("ን", "ውን", "ስ", "ዶ")
        for st, pairs in stem_pos.items():
            pos_sets[st].update(pairs)
        for st, pairs in stem_pos.items():
            mask = stem_flags.get(st, 0)
            if mask & 1:  # E
                for enc in enclitics:
                    w = st + enc
                    if w not in pos_sets:
                        pos_sets[w].update(pairs)
            if mask & 2:  # P
                nom_pairs = [(lem, tag) for lem, tag in pairs if tag != "VB"] or pairs
                for pre in ("ን", "ብ"):
                    pw = pre + st
                    if pw not in pos_sets:
                        pos_sets[pw].update(nom_pairs)
                    if mask & 1:
                        for enc in enclitics:
                            pew = pw + enc
                            if pew not in pos_sets:
                                pos_sets[pew].update(nom_pairs)
            if mask & 4:  # Z
                zw = "ዝ" + st
                vb_pairs = [(lem, "VB") for lem, _ in pairs[:1]]
                pos_sets[zw].update(vb_pairs)
            if mask & 8:  # A
                aw = "ኣይ" + st + "ን"
                vb_pairs = [(lem, "VB") for lem, _ in pairs[:1]]
                pos_sets[aw].update(vb_pairs)
        pos_lex: Dict[str, List[Tuple[str, str]]] = {
            w: sorted(s, key=lambda p: (0 if p[1] == "VB" else 1, p[1], p[0]))
            for w, s in pos_sets.items()
        }
    else:
        pos_lex = build_multi_pos_lexicon(pyfoma_dir)
    pos_out = out_dir / "pos_lexicon.pkl.gz"
    with gzip.open(pos_out, "wb", compresslevel=5) as fh:
        pickle.dump(pos_lex, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"   Wrote {pos_out} ({len(pos_lex):,} words, {pos_out.stat().st_size / 1_048_576:.2f} MB)", flush=True)

    print("4. Building broken-plural misspelling map...", flush=True)
    bp_map = build_broken_plural_misspellings(pyfoma_dir, init_id, is_final, trans)
    bp_out = out_dir / "broken_plurals.pkl.gz"
    with gzip.open(bp_out, "wb", compresslevel=5) as fh:
        pickle.dump(bp_map, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(
        f"   Wrote {bp_out} ({len(bp_map):,} mappings, {bp_out.stat().st_size / 1_048_576:.2f} MB) "
        f"in {time.time() - t0:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
