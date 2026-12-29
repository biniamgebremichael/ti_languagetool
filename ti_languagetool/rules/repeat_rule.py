"""Word repetition, redundancy, and simple-replacement rules for Tigrinya."""

import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

from .base import BaseRule, RuleContext, RuleMatch

# Legitimate Tigrinya reduplicative expressions (e.g. ቀስ ቀስ "slowly", ሓደ ሓደ "some", ገለ ገለ "some")
_VALID_REDUPLICATIVES: Set[str] = {"ቀስ", "ሓደ", "ገለ", "ንእሽቶ", "ቁሩብ"}


class WordRepeatRule(BaseRule):
    rule_id = "TI_WORD_REPEAT_RULE"
    description = "Repeated consecutive word (with Tigrinya reduplicative exemptions)"
    category_id = "MISC"
    category_name = "Miscellaneous"
    issue_type = "duplication"

    def check(self, ctx: RuleContext) -> List[RuleMatch]:
        matches: List[RuleMatch] = []
        for sent in ctx.sentences:
            words = [t for t in sent.words if not t.is_punctuation]
            for i in range(1, len(words)):
                prev_tok = words[i - 1]
                cur_tok = words[i]
                if not cur_tok.is_ethiopic_word or len(cur_tok.text) < 2:
                    continue
                if prev_tok.text == cur_tok.text and cur_tok.text not in _VALID_REDUPLICATIVES:
                    matches.append(
                        RuleMatch(
                            rule_id=self.rule_id,
                            rule_description=self.description,
                            category_id=self.category_id,
                            category_name=self.category_name,
                            issue_type=self.issue_type,
                            message=f"'{cur_tok.text}' ዝብል ቃል ብተደጋጋሚ ተጻሒፉ ኣሎ።",
                            short_message="ተደጋጋሚ ቃል",
                            offset=prev_tok.start,
                            length=cur_tok.end - prev_tok.start,
                            replacements=[cur_tok.text],
                        )
                    )
        return matches


class _PhraseReplaceBase(BaseRule):
    """Shared phrase-level regex replacer for SimpleReplace and Redundancy rules."""

    def __init__(self, data_path: Path):
        self.entries: List[Tuple[re.Pattern, List[str], str]] = []
        if data_path.exists():
            for raw in data_path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                src, rhs = line.split("=", 1)
                src = src.strip()
                parts = [p.strip() for p in rhs.split("|") if p.strip()]
                if not src or not parts:
                    continue
                # If last part has spaces/explanation and there are multiple parts, use it as custom note
                explanation = ""
                if len(parts) >= 2 and len(parts[-1]) > 18:
                    explanation = parts[-1]
                    suggestions = parts[:-1]
                else:
                    suggestions = parts
                pat = re.compile(rf"(?<![\u1200-\u135A]){re.escape(src)}(?![\u1200-\u135A])")
                self.entries.append((pat, suggestions, explanation))

    def _build_message(self, matched: str, suggestions: List[str], explanation: str) -> str:
        return explanation or f"ኣብ ክንዲ '{matched}' '{suggestions[0]}' ምጥቃም ይምረጽ።"

    def check(self, ctx: RuleContext) -> List[RuleMatch]:
        matches: List[RuleMatch] = []
        for pat, suggestions, explanation in self.entries:
            for m in pat.finditer(ctx.full_text):
                matched = m.group(0)
                if matched in ctx.ignore_words:
                    continue
                matches.append(
                    RuleMatch(
                        rule_id=self.rule_id,
                        rule_description=self.description,
                        category_id=self.category_id,
                        category_name=self.category_name,
                        issue_type=self.issue_type,
                        message=self._build_message(matched, suggestions, explanation),
                        short_message=self.short_label,
                        offset=m.start(),
                        length=m.end() - m.start(),
                        replacements=suggestions,
                    )
                )
        return matches


class SimpleReplaceRule(_PhraseReplaceBase):
    rule_id = "TI_SIMPLE_REPLACE"
    description = "Replace common Tigrinya typos and fused colloquialisms"
    category_id = "CONFUSED_WORDS"
    category_name = "Confused Words"
    issue_type = "misspelling"
    short_label = "መኣረምታ ቃል"


class RedundancyRule(_PhraseReplaceBase):
    rule_id = "TI_REDUNDANCY_REPLACE"
    description = "Flag redundant or pleonastic Tigrinya expressions"
    category_id = "REDUNDANCY"
    category_name = "Redundancy"
    issue_type = "style"
    short_label = "ተደጋጋሚ ትርጉም"
