"""YAML-driven pattern & POS grammar rules engine (LanguageTool grammar.xml equivalent)."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from ..nlp.tokenizer import Token
from .base import BaseRule, RuleContext, RuleMatch


@dataclass
class _PatternElem:
    token: Optional[str] = None
    token_regex: Optional[re.Pattern] = None
    pos: Optional[str] = None
    lemma: Optional[str] = None
    mark: bool = False
    skip_max: int = 0  # Allow up to skip_max non-punctuation tokens after this element

    def matches(self, tok: Token) -> bool:
        if self.token is not None and tok.text != self.token:
            return False
        if self.token_regex is not None and not self.token_regex.match(tok.text):
            return False
        if self.pos is not None and self.pos not in tok.pos_tags:
            return False
        if self.lemma is not None and self.lemma not in {lem for lem, _ in tok.readings}:
            return False
        return True


class YamlPatternRule(BaseRule):
    """Single declarative grammar rule loaded from data/grammar_rules.yaml."""

    def __init__(self, spec: Dict[str, Any]):
        self.rule_id = spec["id"]
        self.description = spec.get("name", spec["id"])
        self.category_id = spec.get("category", "GRAMMAR")
        self.category_name = spec.get("category_name", "Grammar")
        self.issue_type = spec.get("issue_type", "grammar")
        self.default_on = bool(spec.get("default_on", True))
        self.message_tmpl: str = spec["message"]
        self.short_message: str = spec.get("short_message", self.description)
        self.suggestion_tmpl: str = spec.get("suggestion_template", "")

        self.pattern: List[_PatternElem] = []
        for elem in spec["pattern"]:
            rx = re.compile(elem["token_regex"]) if "token_regex" in elem else None
            self.pattern.append(
                _PatternElem(
                    token=elem.get("token"),
                    token_regex=rx,
                    pos=elem.get("pos"),
                    lemma=elem.get("lemma"),
                    mark=bool(elem.get("mark", False)),
                    skip_max=int(elem.get("skip_max", 0)),
                )
            )
        self.has_explicit_marks = any(p.mark for p in self.pattern)

    def _match_from(self, words: List[Token], pat_idx: int, word_idx: int) -> Optional[List[Token]]:
        if pat_idx >= len(self.pattern):
            return []
        if word_idx >= len(words):
            return None
        elem = self.pattern[pat_idx]
        tok = words[word_idx]
        if not elem.matches(tok):
            return None
        if pat_idx == len(self.pattern) - 1:
            return [tok]

        for skip in range(0, elem.skip_max + 1):
            nxt_idx = word_idx + 1 + skip
            if nxt_idx >= len(words):
                break
            # Do not skip across punctuation/clause boundaries
            if skip > 0 and words[nxt_idx - 1].is_punctuation:
                break
            tail = self._match_from(words, pat_idx + 1, nxt_idx)
            if tail is not None:
                return [tok] + tail
        return None

    def check(self, ctx: RuleContext) -> List[RuleMatch]:
        if not self.pattern:
            return []
        matches: List[RuleMatch] = []

        for sent in ctx.sentences:
            words = sent.words
            if len(words) < len(self.pattern):
                continue
            for i in range(0, len(words)):
                matched_tokens = self._match_from(words, 0, i)
                if not matched_tokens:
                    continue

                if self.has_explicit_marks:
                    marked = [tok for elem, tok in zip(self.pattern, matched_tokens) if elem.mark]
                else:
                    marked = matched_tokens

                start = marked[0].start
                end = marked[-1].end
                tok_texts = [t.text for t in matched_tokens]

                msg = self.message_tmpl.format(*tok_texts)
                msg_clean = msg.replace("<suggestion>", "").replace("</suggestion>", "")
                repls = [self.suggestion_tmpl.format(*tok_texts)] if self.suggestion_tmpl else []

                matches.append(
                    RuleMatch(
                        rule_id=self.rule_id,
                        rule_description=self.description,
                        category_id=self.category_id,
                        category_name=self.category_name,
                        issue_type=self.issue_type,
                        message=msg_clean,
                        short_message=self.short_message,
                        offset=start,
                        length=end - start,
                        replacements=repls,
                    )
                )
        return matches


def load_yaml_grammar_rules(yaml_path: Path) -> List[BaseRule]:
    if not yaml_path.exists():
        return []
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    return [YamlPatternRule(spec) for spec in raw.get("rules", [])]
