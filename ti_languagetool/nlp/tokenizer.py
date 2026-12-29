"""Sentence and word tokenizers for Tigrinya with exact UTF codepoint offsets."""

import re
from dataclasses import dataclass, field
from typing import List, Tuple

from .clitics import ALL_APOSTROPHE_TAILS
from .geez import ETHIOPIC_WORD_RE

# Sentence terminators in Tigrinya: Ethiopic full stop (።), question mark (፧), paragraph (፨), ASCII .!?
_SENTENCE_SPLIT_RE = re.compile(r"([።፧፨!?]+(?:\s+|$)|\.(?=\s|$)\s*|\n+)")

_LEADING_CLITICS_ALT = "|".join(re.escape(t) for t in ALL_APOSTROPHE_TAILS)

# Word / punctuation / whitespace token scanner.
# Keeps Ethiopic words + internal apostrophe clitics (e.g. ክሓቱ'ውን, ይኽእሉ'ዮም) and
# known leading-apostrophe clitics (e.g. 'ዮም, 'ውን) intact while keeping single quotes ('...') separate.
_TOKEN_RE = re.compile(
    rf"[\u1200-\u135A]+(?:['’‘][\u1200-\u135A]+)+"
    rf"|['’‘](?:{_LEADING_CLITICS_ALT})(?![\u1200-\u135A])"
    r"|[\u1200-\u135A]+"
    r"|[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*"
    r"|[፡።፣፤፥፦፧፨]+"
    r"|[.,;:!?()\[\]{}«»\"'“”‘’/\\-]+"
    r"|\s+"
    r"|."
)

_ETHIOPIC_APOSTROPHE_WORD_RE = re.compile(r"^['’‘]?[\u1200-\u135A]+(?:['’‘][\u1200-\u135A]+)*$")
_PUNCT_RE = re.compile(r"^[፡።፣፤፥፦፧፨.,;:!?()\[\]{}«»\"'“”‘’/\\-]+$")


@dataclass
class Token:
    text: str
    start: int
    end: int
    is_whitespace: bool = False
    is_punctuation: bool = False
    is_ethiopic_word: bool = False
    has_apostrophe: bool = False
    readings: List[Tuple[str, str]] = field(default_factory=list)  # [(lemma, pos), ...]

    @property
    def pos_tags(self) -> List[str]:
        return [pos for _, pos in self.readings]

    @property
    def primary_lemma(self) -> str:
        return self.readings[0][0] if self.readings else self.text


@dataclass
class Sentence:
    text: str
    start: int
    end: int
    tokens: List[Token]
    words: List[Token]  # Non-whitespace tokens


def tokenize_words(text: str, base_offset: int = 0) -> List[Token]:
    """Tokenize text into words, punctuation, and whitespace with exact UTF offsets."""
    tokens: List[Token] = []
    for m in _TOKEN_RE.finditer(text):
        tok_text = m.group(0)
        start = base_offset + m.start()
        end = base_offset + m.end()
        is_ws = tok_text.isspace()
        is_punct = (not is_ws) and bool(_PUNCT_RE.match(tok_text))
        has_apos = (not is_ws) and (not is_punct) and any(c in tok_text for c in ("'", "’", "‘"))
        is_eth = (not is_ws) and (not is_punct) and (
            bool(ETHIOPIC_WORD_RE.match(tok_text))
            or (has_apos and bool(_ETHIOPIC_APOSTROPHE_WORD_RE.match(tok_text)))
        )
        tokens.append(
            Token(
                text=tok_text,
                start=start,
                end=end,
                is_whitespace=is_ws,
                is_punctuation=is_punct,
                is_ethiopic_word=is_eth,
                has_apostrophe=has_apos,
            )
        )
    return tokens


def split_sentences(text: str) -> List[Sentence]:
    """Split Tigrinya text into Sentence objects preserving exact global offsets."""
    if not text:
        return []

    sentences: List[Sentence] = []
    pos = 0
    n = len(text)

    for m in _SENTENCE_SPLIT_RE.finditer(text):
        end = m.end()
        if end > pos:
            chunk = text[pos:end]
            if chunk:
                toks = tokenize_words(chunk, base_offset=pos)
                words = [t for t in toks if not t.is_whitespace]
                sentences.append(Sentence(text=chunk, start=pos, end=end, tokens=toks, words=words))
            pos = end

    if pos < n:
        chunk = text[pos:n]
        toks = tokenize_words(chunk, base_offset=pos)
        words = [t for t in toks if not t.is_whitespace]
        sentences.append(Sentence(text=chunk, start=pos, end=n, tokens=toks, words=words))

    return sentences
