"""Base abstractions for LanguageTool-compatible Tigrinya rules and matches."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import AbstractSet, List, Optional, Tuple

from ..nlp.tokenizer import Sentence


@dataclass
class RuleContext:
    full_text: str
    sentences: List[Sentence]
    ignore_words: AbstractSet[str] = field(default_factory=frozenset)
    max_suggestions: int = 10
    use_context: bool = True


@dataclass
class RuleMatch:
    rule_id: str
    rule_description: str
    category_id: str
    category_name: str
    issue_type: str
    message: str
    short_message: str
    offset: int
    length: int
    replacements: List[str] = field(default_factory=list)
    sub_id: Optional[str] = None


class BaseRule(ABC):
    rule_id: str = ""
    description: str = ""
    category_id: str = "MISC"
    category_name: str = "Miscellaneous"
    issue_type: str = "misspelling"
    default_on: bool = True

    @abstractmethod
    def check(self, ctx: RuleContext) -> List[RuleMatch]:
        """Run rule over the analyzed document and return matches with UTF offsets."""


def build_context_snippet(text: str, offset: int, length: int, window: int = 40) -> Tuple[str, int, int]:
    """Build LanguageTool-compatible context object (`text`, `offset`, `length`)."""
    start = max(0, offset - window)
    end = min(len(text), offset + length + window)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    snippet = f"{prefix}{text[start:end]}{suffix}"
    rel_offset = (offset - start) + len(prefix)
    return snippet, rel_offset, length
