"""DFA-backed Tigrinya spell checker rule (MORFOLOGIK_RULE_TI equivalent)."""

from typing import List

from ..nlp.geez import ETHIOPIC_WORD_RE, has_archaic_geez, normalize_geez
from ..nlp.speller import TigrinyaDFASpeller
from .base import BaseRule, RuleContext, RuleMatch


class TigrinyaSpellerRule(BaseRule):
    rule_id = "MORFOLOGIK_RULE_TI"
    description = "Tigrinya spell checker backed by ti_pyfoma compiled DFA"
    category_id = "TYPOS"
    category_name = "Possible Typo"
    issue_type = "misspelling"

    def __init__(self, speller: TigrinyaDFASpeller):
        self.speller = speller

    def check(self, ctx: RuleContext) -> List[RuleMatch]:
        matches: List[RuleMatch] = []
        for sent in ctx.sentences:
            for tok in sent.words:
                w = tok.text
                if not tok.is_ethiopic_word or len(w) < 2 or not ETHIOPIC_WORD_RE.match(w):
                    continue
                if w in ctx.ignore_words or normalize_geez(w) in ctx.ignore_words:
                    continue
                if self.speller.in_dfa_or_clitic(w):
                    continue

                # If archaic Ge'ez variant normalizes to a valid word, let the dedicated
                # TI_ARCHAIC_GEEZ rule handle it when only archaic chars differ.
                norm = normalize_geez(w)
                if has_archaic_geez(w) and self.speller.in_dfa_or_clitic(norm):
                    continue

                suggestions = self.speller.suggest(
                    w,
                    max_suggestions=ctx.max_suggestions,
                    ignore_words=ctx.ignore_words,
                )
                matches.append(
                    RuleMatch(
                        rule_id=self.rule_id,
                        rule_description=self.description,
                        category_id=self.category_id,
                        category_name=self.category_name,
                        issue_type=self.issue_type,
                        message="ናይ ኣጸሓሕፋ ጌጋ ተረኺቡ።",
                        short_message="ናይ ኣጸሓሕፋ ጌጋ",
                        offset=tok.start,
                        length=tok.end - tok.start,
                        replacements=suggestions,
                    )
                )
        return matches
