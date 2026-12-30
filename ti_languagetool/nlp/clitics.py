"""Table-driven Tigrinya enclitics and apostrophe contractions."""

from typing import Dict, Optional, Tuple

# Apostrophe-contracted forms that represent standalone full words (must be split to full word)
SPLIT_CONTRACTIONS: Dict[str, Tuple[str, str]] = {
    # Copula ('to be') family
    "ዩ": ("እዩ", "copula"),
    "ያ": ("እያ", "copula"),
    "ዮም": ("እዮም", "copula"),
    "የን": ("እየን", "copula"),
    "የ": ("እየ", "copula"),
    "ኻ": ("ኢኻ", "copula"),
    "ኺ": ("ኢኺ", "copula"),
    "ኹም": ("ኢኹም", "copula"),
    "ኽን": ("ኢኽን", "copula"),
    "ና": ("ኢና", "copula"),
    "ንድዩ": ("እንድዩ", "copula"),
    "ንድየ": ("እንድየ", "copula"),
    # Existential ('ኣሎ') family
    "ሎ": ("ኣሎ", "existential"),
    "ላ": ("ኣላ", "existential"),
    "ለዉ": ("ኣለዉ", "existential"),
    "ለዋ": ("ኣለዋ", "existential"),
    "ለኹ": ("ኣለኹ", "existential"),
    "ለና": ("ኣለና", "existential"),
    "ለኻ": ("ኣለኻ", "existential"),
    "ለኺ": ("ኣለኺ", "existential"),
    "ለኹም": ("ኣለኹም", "existential"),
    "ለኽን": ("ኣለኽን", "existential"),
    "ለዎ": ("ኣለዎ", "existential"),
    "ለዋኦ": ("ኣለዋኦ", "existential"),
    # Demonstratives / determiners
    "ዚ": ("እዚ", "demonstrative"),
    "ዛ": ("እዛ", "demonstrative"),
    "ዞም": ("እዞም", "demonstrative"),
    "ዘን": ("እዘን", "demonstrative"),
    "ዚኣ": ("እዚኣ", "demonstrative"),
    "ዚኦም": ("እዚኦም", "demonstrative"),
    "ዚኣቶም": ("እዚኣቶም", "demonstrative"),
    "ቲ": ("እቲ", "determiner"),
    "ታ": ("እታ", "determiner"),
    "ቶም": ("እቶም", "determiner"),
    "ተን": ("እተን", "determiner"),
    "ቲኣ": ("እቲኣ", "determiner"),
    # Standalone conjunction
    "ምበር": ("እምበር", "conjunction"),
}

# Discourse / question enclitics allowed as attached suffixes (both word+suffix and word'suffix)
ALLOWED_ENCLITICS: Tuple[str, ...] = (
    "ውንዶ",
    "ውን",
    "ኳ",
    "ሞ",
    "ኮ",
    "ባ",
    "ስከ",
    "ዶ",
    "ከ",
    "ኸ",
)

# Full particles that should NOT be attached directly without eliding እ- (e.g. ክሓቱእውን -> ክሓቱውን)
FULL_TO_ELIDED_PARTICLE: Dict[str, str] = {
    "እውን": "ውን",
    "እኳ": "ኳ",
    "እሞ": "ሞ",
    "እኮ": "ኮ",
    "እባ": "ባ",
    "እስከ": "ስከ",
}

# Standard fused Prep+Det contractions (used as secondary suggestion for e.g. ኣብ'ዚ -> ኣብ እዚ / ኣብዚ)
PREP_DET_FUSED: Dict[Tuple[str, str], str] = {
    ("ኣብ", "እቲ"): "ኣብቲ",
    ("ኣብ", "እታ"): "ኣብታ",
    ("ኣብ", "እቶም"): "ኣብቶም",
    ("ኣብ", "እተን"): "ኣብተን",
    ("ኣብ", "እዚ"): "ኣብዚ",
    ("ኣብ", "እዛ"): "ኣብዛ",
    ("ኣብ", "እዞም"): "ኣብዞም",
    ("ኣብ", "እዘን"): "ኣብዘን",
    ("ናብ", "እቲ"): "ናብቲ",
    ("ናብ", "እታ"): "ናብታ",
    ("ናብ", "እቶም"): "ናብቶም",
    ("ናብ", "እተን"): "ናብተን",
    ("ናብ", "እዚ"): "ናብዚ",
    ("ናብ", "እዛ"): "ናብዛ",
    ("ካብ", "እቲ"): "ካብቲ",
    ("ካብ", "እታ"): "ካብታ",
    ("ካብ", "እቶም"): "ካብቶም",
    ("ካብ", "እተን"): "ካብተን",
    ("ካብ", "እዚ"): "ካብዚ",
    ("ካብ", "እዛ"): "ካብዛ",
    ("ናይ", "እቲ"): "ናይቲ",
    ("ናይ", "እታ"): "ናይታ",
    ("ናይ", "እቶም"): "ናይቶም",
    ("ናይ", "እተን"): "ናይተን",
    ("ናይ", "እዚ"): "ናይዚ",
    ("ናይ", "እዛ"): "ናይዛ",
    ("ምስ", "እቲ"): "ምስቲ",
    ("ምስ", "እታ"): "ምስታ",
    ("ከም", "እቲ"): "ከምቲ",
    ("ከም", "እዚ"): "ከምዚ",
    ("ስለ", "እዚ"): "ስለዚ",
    ("ን", "እቲ"): "ነቲ",
    ("ን", "እታ"): "ነታ",
    ("ን", "እቶም"): "ነቶም",
    ("ን", "እተን"): "ነተን",
    ("ን", "እዚ"): "ነዚ",
    ("ን", "እዛ"): "ነዛ",
    ("ብ", "እቲ"): "በቲ",
    ("ብ", "እታ"): "በታ",
    ("ብ", "እዚ"): "በዚ",
}

ALL_APOSTROPHE_TAILS: Tuple[str, ...] = tuple(
    sorted(set(SPLIT_CONTRACTIONS.keys()) | set(ALLOWED_ENCLITICS), key=len, reverse=True)
)


def split_apostrophe_token(token: str) -> Optional[Tuple[str, str]]:
    """
    Split an Ethiopic apostrophe token into (left, tail).
    Examples:
      "ይኽእሉ'ዮም" -> ("ይኽእሉ", "ዮም")
      "'ዮም"       -> ("", "ዮም")
      "ክሓቱ'ውን"   -> ("ክሓቱ", "ውን")
    Returns None if token contains no apostrophe.
    """
    norm = token.replace("’", "'").replace("‘", "'")
    if "'" not in norm:
        return None
    left, tail = norm.split("'", 1)
    return left, tail
