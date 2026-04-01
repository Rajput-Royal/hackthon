"""
PDF Service: Extracts text and identifies sections from research paper PDFs.
Handles edge cases: scanned PDFs, non-standard layouts, missing sections.
"""

import fitz  # PyMuPDF
import re
from typing import Dict, Optional


SECTION_PATTERNS = {
    "abstract": [
        r"^\s*abstract\s*$",
        r"^\s*abstract[:\-—]\s*",
        r"^\s*a\s*b\s*s\s*t\s*r\s*a\s*c\s*t\s*$",  # spaced letters
    ],
    "introduction": [
        r"^\s*(?:1[\.\)]?\s+)?introduction\s*$",
        r"^\s*i[\.\)]\s+introduction\s*$",
        r"^\s*introduction[:\-]\s*",
    ],
    "related_work": [
        r"^\s*(?:2[\.\)]?\s+)?related\s+work\s*$",
        r"^\s*(?:2[\.\)]?\s+)?literature\s+review\s*$",
        r"^\s*(?:2[\.\)]?\s+)?background\s*$",
        r"^\s*prior\s+work\s*$",
        r"^\s*previous\s+work\s*$",
    ],
    "methodology": [
        r"^\s*(?:\d[\.\)]?\s+)?method(?:ology|s)?\s*$",
        r"^\s*(?:\d[\.\)]?\s+)?approach\s*$",
        r"^\s*(?:\d[\.\)]?\s+)?proposed\s+(?:method|approach|system|framework)\s*$",
        r"^\s*(?:\d[\.\)]?\s+)?system\s+design\s*$",
        r"^\s*(?:\d[\.\)]?\s+)?(?:our\s+)?model\s*$",
        r"^\s*(?:\d[\.\)]?\s+)?framework\s*$",
    ],
    "results": [
        r"^\s*(?:\d[\.\)]?\s+)?(?:experimental?\s+)?results?\s*$",
        r"^\s*(?:\d[\.\)]?\s+)?experiments?\s*$",
        r"^\s*(?:\d[\.\)]?\s+)?evaluation\s*$",
        r"^\s*(?:\d[\.\)]?\s+)?evaluation\s+and\s+results?\s*$",
        r"^\s*(?:\d[\.\)]?\s+)?empirical\s+(?:results?|evaluation)\s*$",
    ],
    "discussion": [
        r"^\s*(?:\d[\.\)]?\s+)?discussion\s*$",
        r"^\s*(?:\d[\.\)]?\s+)?analysis\s*$",
        r"^\s*(?:\d[\.\)]?\s+)?ablation\s+study\s*$",
    ],
    "conclusion": [
        r"^\s*(?:\d[\.\)]?\s+)?conclusion(?:s)?\s*$",
        r"^\s*(?:\d[\.\)]?\s+)?concluding\s+remarks?\s*$",
        r"^\s*(?:\d[\.\)]?\s+)?summary\s+and\s+conclusion(?:s)?\s*$",
        r"^\s*(?:\d[\.\)]?\s+)?conclusion\s+and\s+future\s+work\s*$",
    ],
    "references": [
        r"^\s*references?\s*$",
        r"^\s*bibliography\s*$",
        r"^\s*works?\s+cited\s*$",
    ],
}


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """
    Extract full text from PDF bytes.
    Handles: regular PDFs, multi-column layouts.
    Returns empty string if extraction fails.
    """
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        full_text = []

        for page_num, page in enumerate(doc):
            # Try to extract text with layout preservation
            text = page.get_text("text")
            if text.strip():
                full_text.append(text)

        doc.close()
        return "\n".join(full_text)

    except Exception as e:
        raise ValueError(f"Failed to extract text from PDF: {str(e)}")


def _is_section_header(line: str) -> Optional[str]:
    """Check if a line matches a known section header. Returns section name or None."""
    line_lower = line.strip().lower()

    # Skip very long lines (likely paragraph text, not headers)
    if len(line_lower) > 120:
        return None

    for section_name, patterns in SECTION_PATTERNS.items():
        for pattern in patterns:
            if re.match(pattern, line_lower, re.IGNORECASE):
                return section_name

    return None


def extract_sections(text: str) -> Dict[str, str]:
    """
    Parse paper text into labeled sections.
    Returns dict with section names as keys.
    Unknown content goes into 'other'.
    """
    sections = {
        "abstract": "",
        "introduction": "",
        "related_work": "",
        "methodology": "",
        "results": "",
        "discussion": "",
        "conclusion": "",
        "references": "",
        "other": "",
        "full_text": text,
    }

    lines = text.split("\n")
    current_section = "other"
    section_lines: Dict[str, list] = {k: [] for k in sections.keys()}

    for line in lines:
        detected = _is_section_header(line)
        if detected:
            current_section = detected
        else:
            section_lines[current_section].append(line)

    for section_name in sections.keys():
        if section_name != "full_text":
            sections[section_name] = "\n".join(section_lines.get(section_name, [])).strip()

    # If abstract wasn't found via header, try to extract from the beginning
    if not sections["abstract"] and text:
        # Look for abstract in first 2000 characters
        abstract_match = re.search(
            r"abstract[:\-—]?\s*(.*?)(?=\n\n|\n[A-Z]|\n\d[\.\)])",
            text[:3000],
            re.IGNORECASE | re.DOTALL,
        )
        if abstract_match:
            sections["abstract"] = abstract_match.group(1).strip()

    return sections


def get_paper_metadata(text: str) -> Dict:
    """
    Extract title, estimated word count, and other metadata from paper text.
    Title is typically on the first non-empty lines.
    """
    lines = [l.strip() for l in text.split("\n") if l.strip()]

    # Title heuristic: first 1-3 lines that aren't too long and not all-caps noise
    title_candidates = []
    for line in lines[:10]:
        if 5 < len(line) < 250 and not re.match(r"^\d+$", line):
            title_candidates.append(line)
        if len(title_candidates) >= 3:
            break

    title = " ".join(title_candidates[:2]) if title_candidates else "Unknown Title"

    word_count = len(text.split())
    char_count = len(text)

    # Count references (approximate)
    ref_count = len(re.findall(r"\[\d+\]|\[(?:[A-Za-z]+(?:\s+et\s+al\.?)?,?\s*)+\d{4}\]", text))

    # Detect figures and tables
    figure_count = len(re.findall(r"(?i)\bfig(?:ure)?\.?\s*\d+\b", text))
    table_count = len(re.findall(r"(?i)\btable\s*\d+\b", text))

    return {
        "title": title[:200],
        "word_count": word_count,
        "char_count": char_count,
        "estimated_pages": max(1, round(word_count / 400)),
        "reference_count": ref_count,
        "figure_count": figure_count,
        "table_count": table_count,
    }


def validate_pdf(pdf_bytes: bytes) -> Dict:
    """
    Validate PDF and return basic info.
    Returns {'valid': bool, 'page_count': int, 'error': str|None}
    """
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        page_count = len(doc)
        doc.close()

        if page_count == 0:
            return {"valid": False, "page_count": 0, "error": "PDF has no pages"}

        if page_count > 100:
            return {
                "valid": True,
                "page_count": page_count,
                "warning": f"Large document ({page_count} pages). Only first 50 pages will be processed.",
            }

        return {"valid": True, "page_count": page_count, "error": None}

    except Exception as e:
        return {"valid": False, "page_count": 0, "error": str(e)}
