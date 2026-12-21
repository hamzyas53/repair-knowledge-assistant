"""Build citation metadata from approved sources and escape display text."""

import html
import unicodedata
from urllib.parse import urlsplit

from repair_assistant.schemas import Chunk, Contract, Source


class Citation(Contract):
    evidence_id: str
    evidence_key: str
    chunk_id: str
    source_id: str
    title: str
    revision: str
    synthetic: bool
    physical_page: int | None = None
    printed_page_label: str | None = None
    ticket_id: str | None = None
    url: str | None = None


def display_text(text: str) -> str:
    clean = "".join(
        " " if char.isspace() else char for char in text
        if char.isspace() or not unicodedata.category(char).startswith("C")
    )
    return html.escape(" ".join(clean.split()), quote=False)


def page_url(url: str | None, page: int | None) -> str | None:
    if not url or not page or any(
        char.isspace() or char in '\\<>"' or unicodedata.category(char).startswith("C") for char in url
    ):
        return None
    try:
        parts = urlsplit(url)
        if (
            parts.scheme != "https" or not parts.hostname or parts.username is not None
            or parts.password is not None or parts.port not in (None, 443)
        ):
            return None
    except ValueError:
        return None
    return parts._replace(fragment=f"page={page}").geturl()


def cite(evidence_id: str, chunk: Chunk, source: Source) -> Citation:
    synthetic = source.source_kind != "public_manual"
    if (
        source.status != "approved" or source.source_id != chunk.source_id
        or source.revision != chunk.source_revision or source.checksum != chunk.source_sha256
        or source.local_path != chunk.source_path or source.source_kind != chunk.source_kind
        or chunk.synthetic != synthetic or not chunk.model_ids
        or not set(chunk.model_ids) <= set(source.model_ids) or chunk.locator() != chunk.evidence_key
        or (chunk.ticket_id is not None) != (source.source_kind == "synthetic_tickets")
    ):
        raise ValueError("cited evidence disagrees with the approved source")
    return Citation(
        evidence_id=evidence_id, evidence_key=chunk.evidence_key, chunk_id=chunk.chunk_id,
        source_id=source.source_id, title=display_text(source.title), revision=source.revision,
        physical_page=chunk.physical_page,
        printed_page_label=display_text(chunk.printed_page_label) if chunk.printed_page_label else None,
        ticket_id=chunk.ticket_id, synthetic=synthetic,
        url=page_url(source.url, chunk.physical_page) if not synthetic else None,
    )


def evidence_details(citation: Citation, chunk: Chunk) -> str:
    """Render a checked source passage as notebook-safe HTML."""
    if (citation.chunk_id, citation.evidence_key) != (chunk.chunk_id, chunk.evidence_key):
        raise ValueError("citation does not match the supplied passage")
    locator = (
        f"Ticket {citation.ticket_id}" if citation.ticket_id
        else f"Physical page {citation.physical_page}"
    )
    kind = "SYNTHETIC" if citation.synthetic else "PUBLIC SOURCE"
    url = None if citation.synthetic else page_url(citation.url, citation.physical_page)
    link = (
        f'<p><a href="{html.escape(url)}" target="_blank" rel="noopener noreferrer">'
        "Open source PDF</a></p>" if url else ""
    )
    summary = html.escape(f"{citation.evidence_id} · {kind} · {locator}")
    title = html.escape(html.unescape(citation.title))
    models = html.escape(", ".join(chunk.model_ids))
    label = (
        f" · Printed label {html.escape(html.unescape(citation.printed_page_label))}"
        if citation.printed_page_label else ""
    )
    return (
        f"<details><summary>{summary}</summary>"
        f"<p>{title} · {models}{label}</p>{link}"
        f'<pre style="white-space:pre-wrap">{html.escape(chunk.text)}</pre></details>'
    )
