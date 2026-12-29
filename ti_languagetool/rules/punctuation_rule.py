"""Ethiopic punctuation, whitespace, double punctuation, and bracket pairing rules."""

import re
from typing import List, Tuple

from ..nlp.geez import ETHIOPIC_ANY_RE
from .base import BaseRule, RuleContext, RuleMatch

_MULTI_SPACE_RE = re.compile(r"[^\S\r\n]{2,}")
_SPACE_BEFORE_ETH_PUNCT_RE = re.compile(r"([^\S\r\n]+)([።፣፤፥፦፧])")
_NO_SPACE_AFTER_ETH_PUNCT_RE = re.compile(r"([።፣፤፥፦፧])([\u1200-\u135A A-Za-z0-9])".replace(" ", ""))
_DOUBLE_ETH_PUNCT_RE = re.compile(r"([።፣፤፥፦])\1+")
_ASCII_PUNCT_IN_GEEZ_RE = re.compile(r"([\u1200-\u135A])([,;])(?=\s|$|[\u1200-\u135A])")

_BRACKET_PAIRS = {"(": ")", "[": "]", "{": "}", "«": "»", "“": "”"}
_CLOSE_TO_OPEN = {v: k for k, v in _BRACKET_PAIRS.items()}


class MultipleWhitespaceRule(BaseRule):
    rule_id = "WHITESPACE_RULE"
    description = "Multiple consecutive spaces"
    category_id = "TYPOGRAPHY"
    category_name = "Typography"
    issue_type = "whitespace"

    def check(self, ctx: RuleContext) -> List[RuleMatch]:
        matches: List[RuleMatch] = []
        for m in _MULTI_SPACE_RE.finditer(ctx.full_text):
            matches.append(
                RuleMatch(
                    rule_id=self.rule_id,
                    rule_description=self.description,
                    category_id=self.category_id,
                    category_name=self.category_name,
                    issue_type=self.issue_type,
                    message="ብዙሕ ተኸታታሊ ባዶ ቦታ (space) ኣሎ።",
                    short_message="ተደጋጋሚ ባዶ ቦታ",
                    offset=m.start(),
                    length=m.end() - m.start(),
                    replacements=[" "],
                )
            )
        return matches


class EthiopicPunctuationRule(BaseRule):
    """Spacing around ።፣፤፥፦፧, double Ethiopic punctuation, and ASCII ,/; in Ge'ez text."""

    rule_id = "TI_PUNCTUATION_RULE"
    description = "Ethiopic punctuation spacing, duplication, and script consistency"
    category_id = "PUNCTUATION"
    category_name = "Punctuation"
    issue_type = "typographical"

    def check(self, ctx: RuleContext) -> List[RuleMatch]:
        text = ctx.full_text
        matches: List[RuleMatch] = []

        # 1. Space before Ethiopic punctuation: "ቃል ።" -> "ቃል።"
        for m in _SPACE_BEFORE_ETH_PUNCT_RE.finditer(text):
            matches.append(
                RuleMatch(
                    rule_id=self.rule_id,
                    sub_id="SPACE_BEFORE_PUNCT",
                    rule_description=self.description,
                    category_id=self.category_id,
                    category_name=self.category_name,
                    issue_type=self.issue_type,
                    message=f"ቅድሚ '{m.group(2)}' ባዶ ቦታ ኣየድልን እዩ።",
                    short_message="ቅድሚ ነጥቢ ባዶ ቦታ",
                    offset=m.start(),
                    length=m.end() - m.start(),
                    replacements=[m.group(2)],
                )
            )

        # 2. Missing space after Ethiopic punctuation: "ቃል።ካልእ" -> "ቃል። ካልእ"
        for m in _NO_SPACE_AFTER_ETH_PUNCT_RE.finditer(text):
            matches.append(
                RuleMatch(
                    rule_id=self.rule_id,
                    sub_id="MISSING_SPACE_AFTER_PUNCT",
                    rule_description=self.description,
                    category_id=self.category_id,
                    category_name=self.category_name,
                    issue_type=self.issue_type,
                    message=f"ድሕሪ '{m.group(1)}' ባዶ ቦታ የድሊ እዩ።",
                    short_message="ድሕሪ ነጥቢ ባዶ ቦታ የለን",
                    offset=m.start(),
                    length=m.end() - m.start(),
                    replacements=[f"{m.group(1)} {m.group(2)}"],
                )
            )

        # 3. Repeated Ethiopic punctuation: "።።" -> "።"
        for m in _DOUBLE_ETH_PUNCT_RE.finditer(text):
            matches.append(
                RuleMatch(
                    rule_id=self.rule_id,
                    sub_id="DOUBLE_PUNCTUATION",
                    rule_description=self.description,
                    category_id=self.category_id,
                    category_name=self.category_name,
                    issue_type=self.issue_type,
                    message=f"ተደጋጋሚ ምልክት ስርዓተ-ነጥቢ '{m.group(0)}'።",
                    short_message="ተደጋጋሚ ስርዓተ-ነጥቢ",
                    offset=m.start(),
                    length=m.end() - m.start(),
                    replacements=[m.group(1)],
                )
            )

        # 4. ASCII comma/semicolon immediately after Ge'ez letter -> suggest ፣ / ፤
        if ETHIOPIC_ANY_RE.search(text):
            for m in _ASCII_PUNCT_IN_GEEZ_RE.finditer(text):
                punct = m.group(2)
                eth_punct = "፣" if punct == "," else "፤"
                matches.append(
                    RuleMatch(
                        rule_id=self.rule_id,
                        sub_id="ASCII_PUNCT_IN_GEEZ",
                        rule_description=self.description,
                        category_id=self.category_id,
                        category_name=self.category_name,
                        issue_type=self.issue_type,
                        message=f"ኣብ ጽሑፍ ግእዝ ኣብ ክንዲ '{punct}' ምልክት '{eth_punct}' ተጠቐም።",
                        short_message="ምልክት ስርዓተ-ነጥቢ ግእዝ",
                        offset=m.start(2),
                        length=1,
                        replacements=[eth_punct],
                    )
                )

        return matches


class UnpairedBracketsRule(BaseRule):
    rule_id = "TI_UNPAIRED_BRACKETS"
    description = "Unpaired brackets or quotation marks"
    category_id = "PUNCTUATION"
    category_name = "Punctuation"
    issue_type = "typographical"

    def check(self, ctx: RuleContext) -> List[RuleMatch]:
        matches: List[RuleMatch] = []
        stack: List[Tuple[str, int]] = []
        for idx, ch in enumerate(ctx.full_text):
            if ch in _BRACKET_PAIRS:
                stack.append((ch, idx))
            elif ch in _CLOSE_TO_OPEN:
                expected_open = _CLOSE_TO_OPEN[ch]
                if stack and stack[-1][0] == expected_open:
                    stack.pop()
                else:
                    matches.append(
                        RuleMatch(
                            rule_id=self.rule_id,
                            rule_description=self.description,
                            category_id=self.category_id,
                            category_name=self.category_name,
                            issue_type=self.issue_type,
                            message=f"መኽፈቲ ዘይብሉ መዕጸዊ '{ch}'።",
                            short_message="ዘይተጻመደ ሓጹር",
                            offset=idx,
                            length=1,
                            replacements=[],
                        )
                    )
        for ch, idx in stack:
            matches.append(
                RuleMatch(
                    rule_id=self.rule_id,
                    rule_description=self.description,
                    category_id=self.category_id,
                    category_name=self.category_name,
                    issue_type=self.issue_type,
                    message=f"መዕጸዊ ዘይብሉ መኽፈቲ '{ch}'።",
                    short_message="ዘይተጻመደ ሓጹር",
                    offset=idx,
                    length=1,
                    replacements=[],
                )
            )
        return matches
