"""Context-sensitive minimal-pair confusable rule (ArabicWrongWordInContextRule pattern)."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from .base import BaseRule, RuleContext, RuleMatch


@dataclass
class _ContextPair:
    word1: str
    word2: str
    ctx1: re.Pattern
    ctx2: re.Pattern
    desc1: str
    desc2: str


class WrongWordInContextRule(BaseRule):
    """Flags confusable Tigrinya pairs (e.g. ሓደ/ሀደ, ዓይኒ/ኣይኒ) when sentence context favors the counterpart."""

    rule_id = "TI_WRONG_WORD_IN_CONTEXT"
    description = "Context-sensitive Tigrinya confusable word pairs"
    category_id = "CONFUSED_WORDS"
    category_name = "Confused Words"
    issue_type = "misspelling"

    def __init__(self, data_path: Path):
        self.by_word: Dict[str, List[_ContextPair]] = {}
        if data_path.exists():
            for raw in data_path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                cols = line.split("\t")
                if len(cols) < 6:
                    continue
                pair = _ContextPair(
                    word1=cols[0].strip(),
                    word2=cols[1].strip(),
                    ctx1=re.compile(cols[2].strip()),
                    ctx2=re.compile(cols[3].strip()),
                    desc1=cols[4].strip(),
                    desc2=cols[5].strip(),
                )
                self.by_word.setdefault(pair.word1, []).append(pair)
                self.by_word.setdefault(pair.word2, []).append(pair)

    def check(self, ctx: RuleContext) -> List[RuleMatch]:
        if not self.by_word:
            return []
        matches: List[RuleMatch] = []

        for sent in ctx.sentences:
            sent_text = sent.text
            for tok in sent.words:
                w = tok.text
                if w in ctx.ignore_words or w not in self.by_word:
                    continue
                for pair in self.by_word[w]:
                    if w == pair.word1:
                        # Only suggest word2 if sentence matches word2 context and NOT word1 context
                        if pair.ctx2.pattern != "^$" and pair.ctx2.search(sent_text) and not pair.ctx1.search(sent_text):
                            matches.append(
                                RuleMatch(
                                    rule_id=self.rule_id,
                                    rule_description=self.description,
                                    category_id=self.category_id,
                                    category_name=self.category_name,
                                    issue_type=self.issue_type,
                                    message=(
                                        f"ኣብዚ ዓውደ-ጽሑፍ '{pair.word2}' ({pair.desc2}) ዲኻ ደሊኻ "
                                        f"ኣብ ክንዲ '{pair.word1}' ({pair.desc1})?"
                                    ),
                                    short_message="ዝመሳሰል ቃል",
                                    offset=tok.start,
                                    length=tok.end - tok.start,
                                    replacements=[pair.word2],
                                )
                            )
                            break
                    elif w == pair.word2:
                        if pair.ctx1.pattern != "^$" and pair.ctx1.search(sent_text) and not pair.ctx2.search(sent_text):
                            matches.append(
                                RuleMatch(
                                    rule_id=self.rule_id,
                                    rule_description=self.description,
                                    category_id=self.category_id,
                                    category_name=self.category_name,
                                    issue_type=self.issue_type,
                                    message=(
                                        f"ኣብዚ ዓውደ-ጽሑፍ '{pair.word1}' ({pair.desc1}) ዲኻ ደሊኻ "
                                        f"ኣብ ክንዲ '{pair.word2}' ({pair.desc2})?"
                                    ),
                                    short_message="ዝመሳሰል ቃል",
                                    offset=tok.start,
                                    length=tok.end - tok.start,
                                    replacements=[pair.word1],
                                )
                            )
                            break
        return matches
