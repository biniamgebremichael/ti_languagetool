"""Tigrinya orthographic normalization (ኅ/ሠ/ፀ -> ሀ/ሰ/ጸ) and document coherency rules."""

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

from ..nlp.geez import has_archaic_geez, normalize_geez
from ..nlp.speller import TigrinyaDFASpeller
from .base import BaseRule, RuleContext, RuleMatch


class ArchaicGeezRule(BaseRule):
    """Flags archaic Ge'ez characters (ኅ, ሠ, ፀ series) and suggests modern Tigrinya Fidel."""

    rule_id = "TI_ARCHAIC_GEEZ"
    description = "Normalize archaic Ge'ez characters (ኅ→ሀ, ሠ→ሰ, ፀ→ጸ)"
    category_id = "TYPOGRAPHY"
    category_name = "Orthography"
    issue_type = "non-conformance"

    def __init__(self, speller: TigrinyaDFASpeller):
        self.speller = speller

    def check(self, ctx: RuleContext) -> List[RuleMatch]:
        matches: List[RuleMatch] = []
        for sent in ctx.sentences:
            for tok in sent.words:
                if not tok.is_ethiopic_word or not has_archaic_geez(tok.text):
                    continue
                if tok.text in ctx.ignore_words:
                    continue
                norm = normalize_geez(tok.text)
                if norm == tok.text:
                    continue
                suggestions = [norm] if self.speller.in_dfa_or_clitic(norm) else self.speller.suggest(norm, max_suggestions=5)
                if norm not in suggestions:
                    suggestions = [norm] + suggestions[:4]
                matches.append(
                    RuleMatch(
                        rule_id=self.rule_id,
                        rule_description=self.description,
                        category_id=self.category_id,
                        category_name=self.category_name,
                        issue_type=self.issue_type,
                        message=f"ዘመናዊ ኣጸሓሕፋ ትግርኛ '{norm}' ምጥቃም ይምረጽ (ኣብ ክንዲ ጥንታዊ ፊደል '{tok.text}')።",
                        short_message="ዘመናዊ ፊደል ትግርኛ",
                        offset=tok.start,
                        length=tok.end - tok.start,
                        replacements=suggestions,
                    )
                )
        return matches


class SpellingCoherencyRule(BaseRule):
    """Flags mixing acceptable variant spellings in the same document (ArabicWordCoherencyRule pattern)."""

    rule_id = "TI_SPELLING_COHERENCY"
    description = "Enforce consistent spelling for acceptable Tigrinya variants within one document"
    category_id = "STYLE"
    category_name = "Style"
    issue_type = "inconsistency"

    def __init__(self, coherency_path: Path):
        self.variant_to_group: Dict[str, Set[str]] = {}
        if coherency_path.exists():
            for raw in coherency_path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                variants = {v.strip() for v in line.split(",") if v.strip()}
                if len(variants) >= 2:
                    for v in variants:
                        self.variant_to_group.setdefault(v, set()).update(variants)

    def check(self, ctx: RuleContext) -> List[RuleMatch]:
        if not self.variant_to_group:
            return []

        # Track first seen variant for each coherency group
        first_seen: Dict[frozenset, str] = {}
        matches: List[RuleMatch] = []

        for sent in ctx.sentences:
            for tok in sent.words:
                w = tok.text
                grp = self.variant_to_group.get(w)
                if not grp:
                    continue
                key = frozenset(grp)
                canonical = first_seen.get(key)
                if canonical is None:
                    first_seen[key] = w
                elif canonical != w:
                    matches.append(
                        RuleMatch(
                            rule_id=self.rule_id,
                            rule_description=self.description,
                            category_id=self.category_id,
                            category_name=self.category_name,
                            issue_type=self.issue_type,
                            message=f"ኣብ ሓደ ጽሑፍ ክልተ ኣጸሓሕፋ ('{canonical}'ን '{w}'ን) ተሓዋዊሱ ኣሎ። ንሓደ ቅዲ ምረጽ።",
                            short_message="ዘይተሳነየ ኣጸሓሕፋ",
                            offset=tok.start,
                            length=tok.end - tok.start,
                            replacements=[canonical],
                        )
                    )
        return matches
