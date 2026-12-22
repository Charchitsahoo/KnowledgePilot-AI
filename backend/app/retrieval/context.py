"""Context selection under a token budget, with prompt-injection-aware formatting.

Retrieved text is untrusted: it is wrapped in ``<source>`` tags whose delimiters cannot
be forged from inside a document, and the system prompt instructs the model to treat it
strictly as data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.ingestion.chunker import estimate_tokens
from app.retrieval.search import Hit

_TAG_RE = re.compile(
    r"<\s*/?\s*(source|sources|system|instructions?|task|documents|evidence|previous_steps|question|conversation_history)\b[^>]*>",
    re.IGNORECASE,
)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_ATTR_RE = re.compile(r'["<>\n\r]')


@dataclass
class ContextSource:
    source_id: str  # "S1", "S2", ...
    hit: Hit


def sanitize_source_text(text: str) -> str:
    """Neutralise anything that could close/open our delimiters or spoof roles."""
    text = _CONTROL_RE.sub("", text)
    return _TAG_RE.sub(lambda m: m.group(0).replace("<", "‹").replace(">", "›"), text)


def _attr(value: str) -> str:
    return _ATTR_RE.sub(" ", value)[:200]


def select_context(
    hits: list[Hit], max_tokens: int, overhead_per_source: int = 40
) -> list[ContextSource]:
    """Take hits in rank order while they fit the budget (skipping ones that don't)."""
    chosen: list[ContextSource] = []
    used = 0
    for hit in hits:
        cost = estimate_tokens(hit.content) + overhead_per_source
        if used + cost > max_tokens:
            continue
        used += cost
        chosen.append(ContextSource(f"S{len(chosen) + 1}", hit))
    return chosen


def format_sources(sources: list[ContextSource]) -> str:
    parts = []
    for s in sources:
        h = s.hit
        pages = ""
        if h.page_start is not None:
            pages = f' pages="{h.page_start}-{h.page_end or h.page_start}"'
        section = " > ".join(h.heading_path)
        parts.append(
            f'<source id="{s.source_id}" document="{_attr(h.document_title)}" '
            f'section="{_attr(section)}"{pages}>\n'
            f"{sanitize_source_text(h.content)}\n</source>"
        )
    return "\n\n".join(parts)
