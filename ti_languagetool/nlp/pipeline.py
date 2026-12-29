"""End-to-end Tigrinya analysis pipeline."""

from pathlib import Path
from typing import AbstractSet, Iterable, List, Optional

from ..rules.base import RuleContext, RuleMatch
from ..rules.registry import RuleRegistry
from .speller import TigrinyaDFASpeller
from .tagger import TigrinyaTagger
from .tokenizer import split_sentences


class TigrinyaPipeline:
    """Thread-safe shared analysis pipeline for Tigrinya text checking."""

    def __init__(self, data_dir: Path, speller: Optional[TigrinyaDFASpeller] = None, tagger: Optional[TigrinyaTagger] = None):
        self.data_dir = data_dir
        self.tagger = tagger or TigrinyaTagger(data_dir / "pos_lexicon.pkl.gz")
        self.speller = speller or TigrinyaDFASpeller(
            data_dir / "dfa.pkl.gz",
            is_nominal_fn=self._is_pure_nominal_for_clitics,
        )
        self.registry = RuleRegistry(data_dir, self.speller, self.tagger)

    def _is_pure_nominal_for_clitics(self, word: str) -> bool:
        """True if word is an established non-verbal nominal suitable for ን-/ብ- + word + -ን."""
        tags = {pos for _, pos in self.tagger.lookup(word)}
        if not (tags & {"NN", "JJ"}) or ("VB" in tags):
            return False
        # Avoid false positives from 0-freq relative verb forms starting with ዝ- unless attested
        if word.startswith("ዝ") and self.speller.freqs.get(word, 0) < 20:
            return False
        return True

    def warmup(self) -> None:
        self.speller.ensure_loaded()
        self.tagger.ensure_loaded()

    def check(
        self,
        text: str,
        *,
        ignore_words: Optional[AbstractSet[str]] = None,
        max_suggestions: int = 10,
        enabled_rules: Optional[Iterable[str]] = None,
        disabled_rules: Optional[Iterable[str]] = None,
        enabled_categories: Optional[Iterable[str]] = None,
        disabled_categories: Optional[Iterable[str]] = None,
        enabled_only: bool = False,
    ) -> List[RuleMatch]:
        if not text:
            return []

        sentences = split_sentences(text)
        self.tagger.tag_sentences(sentences)

        ctx = RuleContext(
            full_text=text,
            sentences=sentences,
            ignore_words=frozenset(ignore_words or ()),
            max_suggestions=max_suggestions,
        )
        active_rules = self.registry.select_rules(
            enabled_rules=enabled_rules,
            disabled_rules=disabled_rules,
            enabled_categories=enabled_categories,
            disabled_categories=disabled_categories,
            enabled_only=enabled_only,
        )

        matches: List[RuleMatch] = []
        for rule in active_rules:
            matches.extend(rule.check(ctx))

        matches.sort(key=lambda m: (m.offset, m.length, m.rule_id))
        return matches
