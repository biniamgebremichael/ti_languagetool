"""Rule for Tigrinya apostrophe abbreviations (copulas, existentials, demonstratives, spaced enclitics)."""

from typing import List

from ..nlp.clitics import (
    ALLOWED_ENCLITICS,
    FULL_TO_ELIDED_PARTICLE,
    PREP_DET_FUSED,
    SPLIT_CONTRACTIONS,
    split_apostrophe_token,
)
from ..nlp.geez import normalize_geez
from ..nlp.speller import TigrinyaDFASpeller
from .base import BaseRule, RuleContext, RuleMatch


class ApostropheContractionRule(BaseRule):
    """
    Flags abbreviated standalone words written with apostrophes (e.g. ይኽእሉ'ዮም, 'ዮም, ከምኡ'ሎ, ኣብ'ዚ, 'ምበር)
    and space-separated apostrophe enclitics (e.g. ክሓቱ 'ውን -> ክሓቱውን).
    Can be skipped via LanguageTool's `disabledRules=TI_APOSTROPHE_CONTRACTION`.
    """

    rule_id = "TI_APOSTROPHE_CONTRACTION"
    description = "Expand apostrophe abbreviations (e.g. 'ዮም -> እዮም, 'ሎ -> ኣሎ, 'ዚ -> እዚ)"
    category_id = "GRAMMAR"
    category_name = "Grammar"
    issue_type = "grammar"

    def __init__(self, speller: TigrinyaDFASpeller):
        self.speller = speller

    def _suggest_left(self, left: str) -> str:
        if not left:
            return ""
        if self.speller.in_dfa_or_clitic(left):
            return left
        sugs = self.speller.suggest(left, max_suggestions=1)
        return sugs[0] if sugs else left

    def check(self, ctx: RuleContext) -> List[RuleMatch]:
        matches: List[RuleMatch] = []
        for sent in ctx.sentences:
            words = sent.words
            for idx, tok in enumerate(words):
                w = tok.text
                if not tok.is_ethiopic_word or not tok.has_apostrophe or w in ctx.ignore_words:
                    continue

                parts = split_apostrophe_token(w)
                if parts is None:
                    continue
                left, tail = parts

                if tail in SPLIT_CONTRACTIONS:
                    full_word, kind = SPLIT_CONTRACTIONS[tail]
                    if left:
                        fixed_left = self._suggest_left(left)
                        repls = [f"{fixed_left} {full_word}"]
                        fused = PREP_DET_FUSED.get((normalize_geez(fixed_left), full_word))
                        if fused:
                            repls.append(fused)
                        msg = f"ምሉእ ቃል '{full_word}' ተፈላልዩ ክጽሓፍ ይምረጽ: '{repls[0]}'።"
                    else:
                        repls = [full_word]
                        msg = f"ምሉእ ቃል '{full_word}' ኣብ ክንዲ ''{tail}' ተጠቐም።"

                    matches.append(
                        RuleMatch(
                            rule_id=self.rule_id,
                            sub_id=f"SPLIT_{kind.upper()}",
                            rule_description=self.description,
                            category_id=self.category_id,
                            category_name=self.category_name,
                            issue_type=self.issue_type,
                            message=msg,
                            short_message="ዝተሓጽረ ቃል ምፍላይ",
                            offset=tok.start,
                            length=tok.end - tok.start,
                            replacements=repls,
                        )
                    )
                elif not left and tail in ALLOWED_ENCLITICS:
                    prev_tok = words[idx - 1] if idx > 0 else None
                    repls = []
                    if prev_tok and prev_tok.is_ethiopic_word and self.speller.in_dfa_or_clitic(prev_tok.text):
                        repls.append(f"{prev_tok.text}{tail}")
                        span_start = prev_tok.start
                        span_len = tok.end - prev_tok.start
                    else:
                        span_start = tok.start
                        span_len = tok.end - tok.start

                    for full_p, elided_p in FULL_TO_ELIDED_PARTICLE.items():
                        if elided_p == tail:
                            if prev_tok and prev_tok.is_ethiopic_word:
                                repls.append(f"{prev_tok.text} {full_p}")
                            else:
                                repls.append(full_p)
                            break

                    if repls:
                        matches.append(
                            RuleMatch(
                                rule_id=self.rule_id,
                                sub_id="SPACED_ENCLITIC",
                                rule_description=self.description,
                                category_id=self.category_id,
                                category_name=self.category_name,
                                issue_type="non-conformance",
                                message=f"''{tail}' ምስቲ ቅድሚኡ ዘሎ ቃል ተላጊቡ ('{repls[0]}') ክጽሓፍ ይምረጽ።",
                                short_message="ጥብቆ ቃል",
                                offset=span_start,
                                length=span_len,
                                replacements=repls,
                            )
                        )
        return matches
