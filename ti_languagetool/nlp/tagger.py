"""Multi-tag Tigrinya POS tagger and rule-based disambiguator."""

import gzip
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

from .geez import normalize_geez
from .tokenizer import Sentence

# High-frequency closed-class overrides so disambiguation stays deterministic
_DETERMINERS = {"እቲ", "እታ", "እቶም", "እተን", "እዚ", "እዛ", "እዞም", "እዘን", "ነቲ", "ነታ", "ነቶም", "ነተን"}
_PRONOUNS = {"ኣነ", "ንሕና", "ንስኻ", "ንስኺ", "ንስኻትኩም", "ንስኻትክን", "ንሱ", "ንሳ", "ንሶም", "ንሰን"}
_COPULAS = {"እዩ", "እያ", "እዮም", "እየን", "ኣይኮነን", "ኣይኰነን"}
_PREPOSITIONS = {"ኣብ", "ናብ", "ካብ", "ናይ", "ምስ", "ከም", "ስለ", "ብዘይ", "ድሕሪ", "ቅድሚ", "ልዕሊ", "ትሕቲ", "ብዛዕባ", "ክሳብ", "ክሳዕ"}
_CONJUNCTIONS = {"ግን", "ግና", "ወይ", "ከኣ", "እንተ", "እንተደኣ"}


class TigrinyaTagger:
    """POS tagger + lightweight contextual disambiguator using ti_pyfoma's multi-POS lexicon."""

    def __init__(self, pos_path: Path):
        self.pos_path = pos_path
        self._loaded = False
        self.lexicon: Dict[str, List[Tuple[str, str]]] = {}

    @classmethod
    def from_dict(cls, lexicon: Dict[str, List[Tuple[str, str]]]) -> "TigrinyaTagger":
        inst = cls(Path(":memory:"))
        inst.lexicon = dict(lexicon)
        inst._loaded = True
        return inst

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        if self.pos_path.exists():
            with gzip.open(self.pos_path, "rb") as fh:
                self.lexicon = pickle.load(fh)
        self._loaded = True

    def lookup(self, word: str) -> List[Tuple[str, str]]:
        self.ensure_loaded()
        norm = normalize_geez(word)
        readings = self.lexicon.get(norm)
        if readings:
            return list(readings)
        if norm in _DETERMINERS:
            return [(norm, "DT")]
        if norm in _PRONOUNS:
            return [(norm, "PRP")]
        if norm in _COPULAS:
            return [(norm, "VB")]
        if norm in _PREPOSITIONS:
            return [(norm, "IN")]
        if norm in _CONJUNCTIONS:
            return [(norm, "CC")]
        return []

    def tag_sentences(self, sentences: List[Sentence]) -> None:
        """Populate token.readings and apply contextual disambiguation rules."""
        self.ensure_loaded()
        for sent in sentences:
            words = sent.words
            for tok in words:
                if tok.is_ethiopic_word:
                    tok.readings = self.lookup(tok.text)
                elif tok.is_punctuation:
                    tok.readings = [(tok.text, "PUNCT")]

            # Disambiguation pass (inspired by LanguageTool HybridDisambiguator)
            for i, tok in enumerate(words):
                if len(tok.readings) <= 1:
                    continue
                prev_tok = words[i - 1] if i > 0 else None
                next_tok = words[i + 1] if i + 1 < len(words) else None
                tags = {pos for _, pos in tok.readings}

                # 1. After determiner (እቲ/እታ/...) or preposition (ኣብ/ናብ/ካብ/ናይ), prefer NN/JJ over VB
                if prev_tok and normalize_geez(prev_tok.text) in (_DETERMINERS | _PREPOSITIONS):
                    preferred = [r for r in tok.readings if r[1] in ("NN", "JJ")]
                    if preferred:
                        tok.readings = preferred
                        continue

                # 2. Preceded by 'ኣይ' negation particle -> prefer VB
                if prev_tok and normalize_geez(prev_tok.text) == "ኣይ" and "VB" in tags:
                    tok.readings = [r for r in tok.readings if r[1] == "VB"]
                    continue

                # 3. At sentence end before sentence-final punctuation -> prefer VB if ambiguous with NN
                if next_tok and next_tok.text in ("።", "፧", ".", "!") and "VB" in tags:
                    # Keep VB first so verb-final Tigrinya SOV clause rules match reliably
                    vb_first = [r for r in tok.readings if r[1] == "VB"] + [r for r in tok.readings if r[1] != "VB"]
                    tok.readings = vb_first
