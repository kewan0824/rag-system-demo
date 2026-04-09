import re
from typing import Dict, List, Tuple


SECTION_HEADER_RE = re.compile(
    r"(?im)^\s*(Article\s+\d+[A-Za-z0-9.\-]*|Section\s+\d+(\.\d+)*[A-Za-z0-9.\-]*|Item\s+\d+[A-Za-z0-9.\-]*|CHAPTER\s+[A-Z0-9.\-]+|\d+\.\s+[^\n]{1,120})\s*$"
)


def normalize_whitespace(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text).replace("\x00", "").strip()


def detect_title(text: str, source_id: str) -> str:
    lines = [normalize_whitespace(x) for x in text.splitlines()]
    lines = [x for x in lines if x]

    if lines:
        first = lines[0]
        if 3 <= len(first) <= 140:
            return first

    return source_id.replace("_", " ").replace("-", " ").strip().title()


def find_section_spans(text: str) -> List[Tuple[int, int, str]]:
    """
    Returns spans like:
    [(start_idx, end_idx, header_text), ...]
    """
    matches = list(SECTION_HEADER_RE.finditer(text))
    spans: List[Tuple[int, int, str]] = []

    if not matches:
        spans.append((0, len(text), "General"))
        return spans

    # Add any preamble before the first detected section
    if matches[0].start() > 0:
        spans.append((0, matches[0].start(), "Preamble"))

    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        header = normalize_whitespace(m.group(0))
        spans.append((start, end, header if header else "General"))

    return spans


def split_large_block(
    block_text: str,
    max_chars: int,
    overlap: int,
) -> List[Tuple[str, int, int]]:
    """
    Sliding-window split within one logical block.
    Returns [(chunk_text, local_start, local_end), ...]
    """
    cleaned = block_text.strip()
    if not cleaned:
        return []

    if len(cleaned) <= max_chars:
        return [(cleaned, 0, len(cleaned))]

    chunks: List[Tuple[str, int, int]] = []
    start = 0
    n = len(cleaned)

    while start < n:
        end = min(start + max_chars, n)

        # prefer a softer boundary if possible
        if end < n:
            soft_break = cleaned.rfind("\n", start, end)
            if soft_break != -1 and soft_break > start + int(max_chars * 0.6):
                end = soft_break

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append((piece, start, end))

        if end >= n:
            break

        start = max(0, end - overlap)

    return chunks


def chunk_text(
    text: str,
    source_id: str,
    max_chars: int = 900,
    overlap: int = 120,
) -> Tuple[List[str], List[Dict]]:
    """
    Section-aware chunking with richer metadata for better citations.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    title = detect_title(text, source_id)

    section_spans = find_section_spans(text)

    chunks: List[str] = []
    metas: List[Dict] = []

    chunk_idx = 0
    for sec_start, sec_end, section_title in section_spans:
        block = text[sec_start:sec_end].strip()
        if not block:
            continue

        subchunks = split_large_block(block, max_chars=max_chars, overlap=overlap)

        for chunk_text_value, local_start, local_end in subchunks:
            global_start = sec_start + local_start
            global_end = sec_start + local_end

            meta = {
                "source_id": source_id,
                "title": title,
                "section_title": section_title,
                "chunk_id": chunk_idx,
                "char_start": global_start,
                "char_end": global_end,
                "text": chunk_text_value,
            }

            chunks.append(chunk_text_value)
            metas.append(meta)
            chunk_idx += 1

    return chunks, metas