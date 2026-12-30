"""Ge'ez / Tigrinya character utilities, normalization, confusables, and edit costs."""

import re
from typing import Dict, List, Set, Tuple

ETHIOPIC_WORD_RE = re.compile(r"^[\u1200-\u135A]+$")
ETHIOPIC_ANY_RE = re.compile(r"[\u1200-\u137F]")
ETHIOPIC_PUNCT = set("፡።፣፤፥፦፧፨")

# Archaic Ge'ez -> canonical modern Tigrinya Fidel normalization
ARCHAIC_GEEZ_MAP: Dict[str, str] = {
    "ኅ": "ሀ", "ኁ": "ሁ", "ኂ": "ሂ", "ኃ": "ሃ", "ኄ": "ሄ", "ኅ": "ህ", "ኆ": "ሆ",
    "ሠ": "ሰ", "ሡ": "ሱ", "ሢ": "ሲ", "ሣ": "ሳ", "ሤ": "ሴ", "ሥ": "ስ", "ሦ": "ሶ", "ሧ": "ሷ",
    "ፀ": "ጸ", "ፁ": "ጹ", "ፂ": "ጺ", "ፃ": "ጻ", "ፄ": "ጼ", "ፅ": "ጽ", "ፆ": "ጾ",
}
_ARCHAIC_TRANS = str.maketrans(ARCHAIC_GEEZ_MAP)
_APOSTROPHE_TRANS = str.maketrans({"’": "'", "‘": "'"})

# Labiovelar / rounded-velar spelling alternates
_LABIOVELAR_SUBS: List[Tuple[str, str]] = [
    ("ቖ", "ቈ"), ("ቖ", "ቆ"), ("ቈ", "ቆ"), ("ቈ", "ቖ"),
    ("ኰ", "ኮ"), ("ኮ", "ኰ"),
    ("ዀ", "ኾ"), ("ኾ", "ዀ"),
    ("ጐ", "ጎ"), ("ጎ", "ጐ"),
    ("ቍ", "ቁ"), ("ቁ", "ቍ"),
    ("ኵ", "ኩ"), ("ኩ", "ኵ"),
    ("ጕ", "ጉ"), ("ጉ", "ጕ"),
]

# Phonetic / orthographic confusable groups for suggestion ranking (never forced unconditionally)
CONFUSABLE_GROUPS: List[Set[str]] = [
    {"ሀ", "ሐ", "ኀ", "አ", "ኣ", "ዐ", "ሃ", "ሓ", "ኃ", "ዓ"},
    {"ሁ", "ሑ", "ኁ", "ኡ", "ዑ"},
    {"ሂ", "ሒ", "ኂ", "ኢ", "ዒ"},
    {"ሄ", "ሔ", "ኄ", "ኤ", "ዔ"},
    {"ህ", "ሕ", "ኅ", "እ", "ዕ"},
    {"ሆ", "ሖ", "ኆ", "ኦ", "ዖ"},
    {"ሰ", "ሠ"}, {"ሱ", "ሡ"}, {"ሲ", "ሢ"}, {"ሳ", "ሣ"}, {"ሴ", "ሤ"}, {"ስ", "ሥ"}, {"ሶ", "ሦ"},
    {"ጸ", "ፀ"}, {"ጹ", "ፁ"}, {"ጺ", "ፂ"}, {"ጻ", "ፃ"}, {"ጼ", "ፄ"}, {"ጽ", "ፅ"}, {"ጾ", "ፆ"},
    {"ቀ", "ቐ"}, {"ቁ", "ቑ"}, {"ቂ", "ቒ"}, {"ቃ", "ቓ"}, {"ቄ", "ቔ"}, {"ቅ", "ቕ"}, {"ቆ", "ቖ", "ቈ", "ቘ"},
    {"ቈ", "ቆ", "ቖ"}, {"ኰ", "ኮ"}, {"ዀ", "ኾ", "ኮ"}, {"ጐ", "ጎ"}, {"ቍ", "ቁ"}, {"ኵ", "ኩ"}, {"ጕ", "ጉ"},
    {"ከ", "ኸ"}, {"ኩ", "ኹ"}, {"ኪ", "ኺ"}, {"ካ", "ኻ"}, {"ኬ", "ኼ"}, {"ክ", "ኽ"}, {"ኮ", "ኾ"},
]

CONFUSABLE_MAP: Dict[str, Set[str]] = {}
for _grp in CONFUSABLE_GROUPS:
    for _ch in _grp:
        CONFUSABLE_MAP.setdefault(_ch, set()).update(_grp)

# Precomputed 0.20-cost substitution neighbors per Fidel character (confusables + vowel-order series).
# Avoids calling geez_sub_cost() across all ~150+ outgoing DFA transitions inside beam search.
LOW_COST_SUB_SETS: Dict[str, frozenset] = {}
LOW_COST_SUB_NEIGHBORS: Dict[str, Tuple[str, ...]] = {}


def _init_low_cost_tables() -> None:
    all_chars = set(CONFUSABLE_MAP.keys()) | {chr(cp) for cp in range(0x1200, 0x1358)}
    for ch in all_chars:
        neighbors: Set[str] = set(CONFUSABLE_MAP.get(ch, ()))
        oc = ord(ch)
        if 0x1200 <= oc <= 0x1357:
            base = 0x1200 + ((oc - 0x1200) // 8) * 8
            for k in range(8):
                neighbors.add(chr(base + k))
        neighbors.discard(ch)
        if neighbors:
            LOW_COST_SUB_SETS[ch] = frozenset(neighbors)
            LOW_COST_SUB_NEIGHBORS[ch] = tuple(sorted(neighbors))


_init_low_cost_tables()


def normalize_geez(text: str) -> str:
    """Normalize archaic Ge'ez letters (ኅ/ሠ/ፀ) and smart apostrophes."""
    if not text:
        return ""
    return text.translate(_ARCHAIC_TRANS).translate(_APOSTROPHE_TRANS)


def has_archaic_geez(word: str) -> bool:
    """Return True if word contains archaic ኅ/ሠ/ፀ series characters."""
    return any(ch in ARCHAIC_GEEZ_MAP for ch in word)


def labiovelar_variants(word: str) -> List[str]:
    """Generate orthographic labiovelar alternates for a Tigrinya word."""
    norm = normalize_geez(word)
    variants: List[str] = []
    seen = {norm}
    for src, dst in _LABIOVELAR_SUBS:
        if src in norm:
            cand = norm.replace(src, dst)
            if cand not in seen:
                seen.add(cand)
                variants.append(cand)
    return variants


def geez_sub_cost(a: str, b: str) -> float:
    """Substitution cost tuned for Tigrinya: Fidel confusables & vowel orders << consonant swaps."""
    if a == b:
        return 0.0
    if b in CONFUSABLE_MAP.get(a, ()):
        return 0.20
    oa, ob = ord(a), ord(b)
    if 0x1200 <= oa <= 0x1357 and 0x1200 <= ob <= 0x1357:
        if (oa - 0x1200) // 8 == (ob - 0x1200) // 8:
            return 0.20
    return 1.15
