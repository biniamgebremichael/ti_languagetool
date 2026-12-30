"""Word boundary & wrongly merged preposition+word split rules (adapted from ti_pyfoma)."""

import re
from typing import List, Set

from ..nlp.geez import normalize_geez
from ..nlp.speller import TigrinyaDFASpeller
from ..nlp.tagger import TigrinyaTagger
from .base import BaseRule, RuleContext, RuleMatch

_MERGED_PREP_RE = re.compile(r"^(ስለ|ምስ|ከም|እንተ|ብዘይ|ካብ|ናብ)(.+)$")
_NON_SPLITTABLE: Set[str] = {
    "ስለምንታይ", "ስለዚ", "ምስቲ", "ምስታ", "ምስቶም", "ምስተን", "ምስዚ", "ምስዛ",
    "ከምቲ", "ከምታ", "ከምቶም", "ከምተን", "ከምዚ", "ከምዛ", "ከምኡ",
    "እንተደኣ", "እንተኾነ", "እንተዀነ", "ብዘይካ",
    "ካብቲ", "ካብታ", "ካብቶም", "ካብተን", "ካብዚ", "ካብዛ", "ካብዞም", "ካብዘን",
    "ናብቲ", "ናብታ", "ናብቶም", "ናብተን", "ናብዚ", "ናብዛ", "ናብዞም", "ናብዘን",
    "ካብኣቶም", "ካብኣተን", "ካብኣታቶም", "ካብኣታተን",
    "ናብኣቶም", "ናብኣተን", "ናብኣታቶም", "ናብኣታተን",
    "ካብዚኣቶም", "ካብዚኣተን", "ናብዚኣቶም", "ናብዚኣተን",
    "ናብራ", "ናብራታት", "ናብራታትን",
    "ናብራይ", "ናብራይን", "ናብራኡ", "ናብራኡን", "ናብራኣ", "ናብራኣን",
    "ናብራና", "ናብራናን", "ናብራኦም", "ናብራኦምን", "ናብራአን", "ናብራአንን",
    "ናብራኻ", "ናብራኻን", "ናብራኺ", "ናብራኺን", "ናብራኹም", "ናብራኹምን", "ናብራኽን", "ናብራኽንን",
    "ናብርኦም", "ናብርኦምን", "ናብርአን", "ናብርአንን", "ናብረአን", "ናብረአንን",
}


class WordBoundaryRule(BaseRule):
    """Detects wrongly merged preposition/conjunction + word tokens (e.g. ስለ+verb/noun)."""

    rule_id = "TI_WORD_BOUNDARY_SPLIT"
    description = "Split wrongly merged preposition/conjunction + word tokens"
    category_id = "GRAMMAR"
    category_name = "Grammar"
    issue_type = "grammar"

    def __init__(self, speller: TigrinyaDFASpeller, tagger: TigrinyaTagger):
        self.speller = speller
        self.tagger = tagger

    def check(self, ctx: RuleContext) -> List[RuleMatch]:
        matches: List[RuleMatch] = []
        for sent in ctx.sentences:
            for tok in sent.words:
                w = tok.text
                if not tok.is_ethiopic_word or w in _NON_SPLITTABLE or w in ctx.ignore_words:
                    continue
                m = _MERGED_PREP_RE.match(w)
                if not m:
                    continue
                pre, rest = m.group(1), m.group(2)
                if len(rest) <= 2:
                    continue
                # If rest is a valid word and either rest is a verb or len(rest) > 3 with valid POS,
                # flag when the merged token isn't an established single closed-class word.
                if not self.speller.in_dfa_or_clitic(rest):
                    continue
                rest_tags = {pos for _, pos in self.tagger.lookup(normalize_geez(rest))}
                word_tags = {pos for _, pos in tok.readings}
                is_verb_split = any(t.startswith("V") for t in rest_tags) or any(t.startswith("V") for t in word_tags)
                if (is_verb_split and len(rest) > 2) or (len(rest) > 3 and rest_tags and not self.speller.in_dfa_or_clitic(w)):
                    suggestion = f"{pre} {rest}"
                    matches.append(
                        RuleMatch(
                            rule_id=self.rule_id,
                            rule_description=self.description,
                            category_id=self.category_id,
                            category_name=self.category_name,
                            issue_type=self.issue_type,
                            message=f"'{pre}' ምስ '{rest}' ተፈላልዩ ክጽሓፍ ይግባእ: '<suggestion>{suggestion}</suggestion>'።",
                            short_message="ዝተጣበቑ ቃላት ምፍላይ",
                            offset=tok.start,
                            length=tok.end - tok.start,
                            replacements=[suggestion],
                        )
                    )
        return matches
