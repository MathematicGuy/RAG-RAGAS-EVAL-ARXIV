"""Research-paper corpus helpers.

This module is the deep interface for the v1 paper corpus. Public task
functions continue to live in the task modules; paper-specific identity,
metadata normalization, and local PDF discovery stay concentrated here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).parent.parent
LANDING_RESEARCH_DIR = PROJECT_DIR / "data" / "landing" / "research"
STANDARDIZED_RESEARCH_DIR = PROJECT_DIR / "data" / "standardized" / "research"

YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b", re.IGNORECASE)
ARXIV_RE = re.compile(r"\barXiv[:\s]*(\d{4}\.\d{4,5}(?:v\d+)?)\b", re.IGNORECASE)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class PaperMetadata:
    """Normalized metadata for a scientific paper."""

    title: str
    authors: str = ""
    year: str = ""
    doi: str = ""
    arxiv_id: str = ""
    source_label: str = ""


@dataclass(frozen=True)
class PaperDocument:
    """A standardized markdown paper plus normalized metadata."""

    path: Path
    content: str
    metadata: PaperMetadata


@dataclass(frozen=True)
class PaperSection:
    """A section block used by section-aware chunking."""

    title: str
    content: str


@dataclass(frozen=True)
class EvidenceChunk:
    """Retrieved scientific evidence with paper and section metadata."""

    content: str
    metadata: dict
    score: float = 0.0


def discover_local_pdfs() -> list[Path]:
    """Return local paper PDFs for v1 ingestion.

    The intended source is data/landing/research. The fallback keeps the
    current workspace usable when PDFs were placed in data/standardized/research
    before the research pipeline existed.
    """

    candidates: list[Path] = []
    for directory in (LANDING_RESEARCH_DIR, STANDARDIZED_RESEARCH_DIR):
        if directory.exists():
            candidates.extend(sorted(path for path in directory.iterdir() if path.suffix.lower() == ".pdf"))
    return list(dict.fromkeys(candidates))


def normalize_title(stem: str) -> str:
    return re.sub(r"[_-]+", " ", stem).strip().title()


def infer_authors(content: str) -> str:
    lines = [line.strip() for line in content.splitlines()[:30] if line.strip()]
    if len(lines) < 2:
        return ""
    for line in lines[1:8]:
        lower = line.lower()
        if any(skip in lower for skip in ("abstract", "introduction", "doi", "arxiv")):
            continue
        letters = [ch for ch in line if ch.isalpha()]
        uppercase_ratio = sum(1 for ch in letters if ch.isupper()) / max(1, len(letters))
        if uppercase_ratio > 0.65:
            continue
        if "," in line or " and " in lower:
            return re.sub(r"\s+", " ", line).strip()
    return ""


def infer_title(path: Path, content: str) -> str:
    heading = re.search(r"^#\s+(.+)$", content, flags=re.MULTILINE)
    if heading:
        return heading.group(1).strip()
    first_text = next((line.strip() for line in content.splitlines() if line.strip()), "")
    if first_text and len(first_text) <= 180 and not first_text.startswith("## "):
        return first_text
    return normalize_title(path.stem)


def normalize_paper_metadata(path: Path, content: str) -> PaperMetadata:
    title = infer_title(path, content)
    authors = infer_authors(content)
    doi_match = DOI_RE.search(content[:5000])
    arxiv_match = ARXIV_RE.search(content[:5000])
    arxiv_id = arxiv_match.group(1) if arxiv_match else ""
    arxiv_year = ""
    if arxiv_id:
        yy = arxiv_id[:2]
        arxiv_year = f"20{yy}" if int(yy) < 90 else f"19{yy}"
    year_match = YEAR_RE.search(path.name) or YEAR_RE.search(content[:3000])
    year = arxiv_year or (year_match.group(1) if year_match else "")
    doi = doi_match.group(0) if doi_match else ""
    source_label = citation_label(title=title, authors=authors, year=year)
    return PaperMetadata(
        title=title,
        authors=authors,
        year=year,
        doi=doi,
        arxiv_id=arxiv_id,
        source_label=source_label,
    )


def first_author(authors: str) -> str:
    if not authors:
        return ""
    first = re.split(r",| and |\band\b", authors, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    first = re.sub(r"[^A-Za-zÀ-ỹ\s'-]", "", first).strip()
    parts = first.split()
    return parts[-1] if parts else ""


def citation_label(title: str, authors: str = "", year: str = "") -> str:
    author = first_author(authors)
    if author and year:
        return f"{author} et al., {year}"
    if author:
        return author
    if year:
        return f"{title}, {year}"
    return title


def section_blocks(content: str) -> list[PaperSection]:
    """Split markdown into section blocks; fall back to one full-paper block."""

    matches = list(HEADING_RE.finditer(content))
    if not matches:
        return [PaperSection(title="", content=content)]

    sections: list[PaperSection] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(content)
        title = match.group(2).strip()
        block = content[start:end].strip()
        if block:
            sections.append(PaperSection(title=title, content=f"{match.group(0)}\n\n{block}"))
    return sections or [PaperSection(title="", content=content)]


def markdown_front_matter(metadata: PaperMetadata, source_file: Path) -> str:
    lines = [
        f"# {metadata.title}",
        "",
        f"**Source file:** {source_file.name}",
        f"**Citation label:** {metadata.source_label}",
    ]
    if metadata.authors:
        lines.append(f"**Authors:** {metadata.authors}")
    if metadata.year:
        lines.append(f"**Year:** {metadata.year}")
    if metadata.doi:
        lines.append(f"**DOI:** {metadata.doi}")
    if metadata.arxiv_id:
        lines.append(f"**arXiv ID:** {metadata.arxiv_id}")
    lines.extend(["", "---", ""])
    return "\n".join(lines)
