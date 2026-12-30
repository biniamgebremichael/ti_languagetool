"""Rule registry and LanguageTool-compatible rule/category filter."""

from pathlib import Path
from typing import Iterable, List, Optional, Set

from ..nlp.reranker import TiRoBERTaReranker
from ..nlp.speller import TigrinyaDFASpeller
from ..nlp.tagger import TigrinyaTagger
from .base import BaseRule
from .context_confusion_rule import ContextConfusionRule
from .context_rule import WrongWordInContextRule
from .contraction_rule import ApostropheContractionRule
from .grammar_rule import load_yaml_grammar_rules
from .orthography_rule import ArchaicGeezRule, SpellingCoherencyRule
from .punctuation_rule import EthiopicPunctuationRule, MultipleWhitespaceRule, UnpairedBracketsRule
from .repeat_rule import RedundancyRule, SimpleReplaceRule, WordRepeatRule
from .speller_rule import TigrinyaSpellerRule
from .word_boundary_rule import WordBoundaryRule


class RuleRegistry:
    def __init__(
        self,
        data_dir: Path,
        speller: TigrinyaDFASpeller,
        tagger: TigrinyaTagger,
        reranker: Optional[TiRoBERTaReranker] = None,
    ):
        self.rules: List[BaseRule] = [
            TigrinyaSpellerRule(speller, reranker=reranker, tagger=tagger),
            ContextConfusionRule(speller, reranker=reranker),
            ApostropheContractionRule(speller),
            ArchaicGeezRule(speller),
            MultipleWhitespaceRule(),
            EthiopicPunctuationRule(),
            UnpairedBracketsRule(),
            WordBoundaryRule(speller, tagger),
            SpellingCoherencyRule(data_dir / "coherency.txt"),
            WordRepeatRule(),
            SimpleReplaceRule(data_dir / "replaces.txt"),
            RedundancyRule(data_dir / "redundancies.txt"),
            WrongWordInContextRule(data_dir / "wrong_word_in_context.txt"),
            *load_yaml_grammar_rules(data_dir / "grammar_rules.yaml"),
        ]

    def select_rules(
        self,
        enabled_rules: Optional[Iterable[str]] = None,
        disabled_rules: Optional[Iterable[str]] = None,
        enabled_categories: Optional[Iterable[str]] = None,
        disabled_categories: Optional[Iterable[str]] = None,
        enabled_only: bool = False,
    ) -> List[BaseRule]:
        en_r: Set[str] = set(enabled_rules or ())
        dis_r: Set[str] = set(disabled_rules or ())
        en_c: Set[str] = set(enabled_categories or ())
        dis_c: Set[str] = set(disabled_categories or ())

        selected: List[BaseRule] = []
        for rule in self.rules:
            if enabled_only:
                if rule.rule_id in en_r or rule.category_id in en_c:
                    if rule.rule_id not in dis_r and rule.category_id not in dis_c:
                        selected.append(rule)
                continue

            active = rule.default_on or (rule.rule_id in en_r) or (rule.category_id in en_c)
            if rule.rule_id in dis_r or rule.category_id in dis_c:
                active = False
            if active:
                selected.append(rule)
        return selected

    def list_metadata(self) -> List[dict]:
        return [
            {
                "id": r.rule_id,
                "description": r.description,
                "category": {"id": r.category_id, "name": r.category_name},
                "issueType": r.issue_type,
                "defaultOn": r.default_on,
            }
            for r in self.rules
        ]
