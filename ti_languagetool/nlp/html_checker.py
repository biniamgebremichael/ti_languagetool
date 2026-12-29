"""HTML-aware text extraction, sanitization, and match-span annotation for Tigrinya."""

import html
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Dict, List, Optional, Tuple

from ..rules.base import RuleMatch

_BLOCK_TAGS = {
    "address", "article", "aside", "blockquote", "br", "dd", "div", "dl", "dt",
    "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2", "h3",
    "h4", "h5", "h6", "header", "hr", "li", "main", "nav", "ol", "p", "pre",
    "section", "table", "td", "th", "tr", "ul",
}
_VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
_SKIP_CONTENT_TAGS = {"script", "style", "noscript", "template"}


@dataclass
class _HtmlNode:
    kind: str  # "tag" | "text"
    raw_html: str = ""
    text: str = ""
    plain_start: int = 0
    plain_end: int = 0


class _SafeHtmlExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.nodes: List[_HtmlNode] = []
        self.plain_parts: List[str] = []
        self.plain_len: int = 0
        self._skip_depth: int = 0

    def _append_block_break(self) -> None:
        if self.plain_parts and not self.plain_parts[-1].endswith("\n"):
            self.plain_parts.append("\n")
            self.plain_len += 1

    def _append_text(self, text: str) -> None:
        if not text:
            return
        start = self.plain_len
        end = start + len(text)
        self.nodes.append(_HtmlNode(kind="text", text=text, plain_start=start, plain_end=end))
        self.plain_parts.append(text)
        self.plain_len = end

    @staticmethod
    def _sanitize_attrs(attrs: List[Tuple[str, Optional[str]]]) -> str:
        safe: List[str] = []
        for k, v in attrs:
            kl = k.lower()
            if kl.startswith("on"):
                continue
            val = v or ""
            if kl in ("href", "src") and val.strip().lower().startswith("javascript:"):
                continue
            if v is None:
                safe.append(kl)
            else:
                safe.append(f'{kl}="{html.escape(val, quote=True)}"')
        return (" " + " ".join(safe)) if safe else ""

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tl = tag.lower()
        if tl in _SKIP_CONTENT_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if tl in _BLOCK_TAGS and tl != "br":
            self._append_block_break()
        attr_str = self._sanitize_attrs(attrs)
        self.nodes.append(_HtmlNode(kind="tag", raw_html=f"<{tl}{attr_str}>"))
        if tl == "br":
            self._append_block_break()

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tl = tag.lower()
        if tl in _SKIP_CONTENT_TAGS or self._skip_depth > 0:
            return
        attr_str = self._sanitize_attrs(attrs)
        self.nodes.append(_HtmlNode(kind="tag", raw_html=f"<{tl}{attr_str} />"))
        if tl in ("br", "hr"):
            self._append_block_break()

    def handle_endtag(self, tag: str) -> None:
        tl = tag.lower()
        if tl in _SKIP_CONTENT_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if tl not in _VOID_TAGS:
            self.nodes.append(_HtmlNode(kind="tag", raw_html=f"</{tl}>"))
        if tl in _BLOCK_TAGS:
            self._append_block_break()

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        self._append_text(data)

    def handle_entityref(self, name: str) -> None:
        if self._skip_depth > 0:
            return
        decoded = html.unescape(f"&{name};")
        # Normalize non-breaking spaces to regular space for spell/grammar rules
        if decoded == "\u00a0":
            decoded = " "
        self._append_text(decoded)

    def handle_charref(self, name: str) -> None:
        if self._skip_depth > 0:
            return
        decoded = html.unescape(f"&#{name};")
        if decoded == "\u00a0":
            decoded = " "
        self._append_text(decoded)


def extract_plain_from_html(raw_html: str) -> Tuple[str, List[_HtmlNode]]:
    """Extract plain text and sanitized DOM nodes with exact plain-text offsets."""
    parser = _SafeHtmlExtractor()
    parser.feed(raw_html or "")
    parser.close()
    return "".join(parser.plain_parts), parser.nodes


def render_annotated_html(nodes: List[_HtmlNode], matches: List[RuleMatch]) -> str:
    """Wrap matched ranges in sanitized HTML text nodes with non-overlapping Grammarly-style spans."""
    # Sort and de-overlap matches by plain-text span (keep primary/first match per span)
    indexed: List[Tuple[int, RuleMatch]] = []
    occupied_until = -1
    for idx, m in enumerate(matches):
        if m.length <= 0:
            continue
        if m.offset < occupied_until:
            continue
        indexed.append((idx, m))
        occupied_until = m.offset + m.length

    out: List[str] = []
    for node in nodes:
        if node.kind == "tag":
            out.append(node.raw_html)
            continue

        t = node.text
        n_start = node.plain_start
        n_end = node.plain_end
        if not t:
            continue

        # Find all matches intersecting [n_start, n_end)
        cursor = 0
        for m_idx, m in indexed:
            m_start = m.offset
            m_end = m.offset + m.length
            if m_end <= n_start or m_start >= n_end:
                continue

            local_s = max(0, m_start - n_start)
            local_e = min(len(t), m_end - n_start)
            if local_s > cursor:
                out.append(html.escape(t[cursor:local_s], quote=False))
            seg = html.escape(t[local_s:local_e], quote=False)
            issue_cls = (
                "ti-lt-spelling"
                if m.issue_type == "misspelling"
                else ("ti-lt-style" if m.issue_type in ("style", "inconsistency", "non-conformance") else "ti-lt-grammar")
            )
            out.append(
                f'<span class="ti-lt-mark {issue_cls}" data-match-id="{m_idx}" '
                f'data-rule-id="{html.escape(m.rule_id, quote=True)}" '
                f'data-issue-type="{html.escape(m.issue_type, quote=True)}">{seg}</span>'
            )
            cursor = local_e

        if cursor < len(t):
            out.append(html.escape(t[cursor:], quote=False))

    return "".join(out)
