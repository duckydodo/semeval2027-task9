#!/usr/bin/env python3
"""Canonical multi-language data loader and submission writer for SemEval-2027 Task 9."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

DATA_ROOT = Path("trialdataSemEval2027Task9")
LANGS = ("BG", "EN", "PT", "RU")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".gif")


@dataclass
class Subtask1Sample:
    """Single paragraph instance for Subtask 1."""

    lang: str
    doc_id: str
    start: int
    end: int
    text: str
    title: str
    full_text: str
    labels: set[str] = field(default_factory=set)

    @property
    def key(self) -> tuple[str, int, int]:
        return (self.doc_id, self.start, self.end)


@dataclass
class Subtask2Sample:
    """Single image-article instance for Subtask 2 (2a: image+article, 2b: +ST1 frames)."""

    lang: str
    image_id: str
    image_path: Path
    doc_id: str
    title: str
    full_text: str
    labels: set[str] = field(default_factory=set)
    st1_frames: list[set[str]] = field(default_factory=list)

    @property
    def key(self) -> tuple[str]:
        return (self.image_id,)


def load_labels(labels_path: Path = DATA_ROOT / "labels.txt") -> list[str]:
    """Load the 14 official framing labels."""
    return [line.strip() for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_raw_doc(raw_path: Path) -> tuple[str, str]:
    """Read raw document preserving exact newlines; return (full_text, title)."""
    with open(raw_path, "r", encoding="utf-8", newline="") as f:
        full_text = f.read()
    first_line = ""
    for line in full_text.splitlines():
        if line.strip():
            first_line = line.strip()
            break
    return full_text, first_line


def _normalize_labels(raw_labels: Iterable[str]) -> set[str]:
    """Normalize '-' and empty strings to an empty label set."""
    return {lbl.strip() for lbl in raw_labels if lbl.strip() and lbl.strip() != "-"}


def _resolve_article_path(raw_dir: Path, image_name: str) -> Path:
    """Resolve article .txt path from image filename, handling TRAIL/TRIAL variations."""
    stem = Path(image_name).stem
    candidates = [
        raw_dir / f"{stem}.txt",
        raw_dir / f"{stem.replace('TRAIL', 'TRIAL')}.txt",
        raw_dir / f"{stem.replace('TRIAL', 'TRAIL')}.txt",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(f"No matching article .txt for {image_name} in {raw_dir}")


def load_subtask1(
    lang: str,
    data_root: Path = DATA_ROOT,
    ann_filename: str = "subtask-1-annotations.txt",
    labeled: bool = True,
) -> list[Subtask1Sample]:
    """Load Subtask 1 paragraph samples for a language."""
    lang_dir = data_root / lang
    ann_path = lang_dir / ann_filename
    raw_dir = lang_dir / "raw-documents"

    doc_cache: dict[str, tuple[str, str]] = {}
    samples: list[Subtask1Sample] = []

    for line in ann_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        doc_id = parts[0]
        start, end = int(parts[1]), int(parts[2])
        labels = _normalize_labels(parts[3:]) if labeled else set()

        if doc_id not in doc_cache:
            doc_cache[doc_id] = _read_raw_doc(raw_dir / doc_id)
        full_text, title = doc_cache[doc_id]

        samples.append(
            Subtask1Sample(
                lang=lang,
                doc_id=doc_id,
                start=start,
                end=end,
                text=full_text[start:end],
                title=title,
                full_text=full_text,
                labels=labels,
            )
        )
    return samples


def load_subtask2(
    lang: str,
    data_root: Path = DATA_ROOT,
    ann_filename: str = "subtask-2-annotations.txt",
    labeled: bool = True,
    st1_samples: list[Subtask1Sample] | None = None,
) -> list[Subtask2Sample]:
    """Load Subtask 2 image-article samples, optionally attaching Subtask 1 frames."""
    lang_dir = data_root / lang
    ann_path = lang_dir / ann_filename
    raw_dir = lang_dir / "raw-documents"

    st1_by_doc: dict[str, list[set[str]]] = {}
    if st1_samples is not None:
        for s in st1_samples:
            st1_by_doc.setdefault(s.doc_id, []).append(s.labels)

    samples: list[Subtask2Sample] = []
    for line in ann_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        image_id = parts[0]
        image_path = raw_dir / image_id
        if image_path.suffix.lower() not in IMAGE_EXTS:
            raise ValueError(f"Unsupported image extension: {image_id}")

        article_path = _resolve_article_path(raw_dir, image_id)
        full_text, title = _read_raw_doc(article_path)
        labels = _normalize_labels(parts[1:]) if labeled else set()

        samples.append(
            Subtask2Sample(
                lang=lang,
                image_id=image_id,
                image_path=image_path,
                doc_id=article_path.name,
                title=title,
                full_text=full_text,
                labels=labels,
                st1_frames=st1_by_doc.get(article_path.name, []),
            )
        )
    return samples


def write_submission(
    records: list[tuple[tuple, set[str]]],
    out_path: Path,
    subtask: int,
    valid_labels: set[str],
) -> None:
    """Write strictly formatted, validated TSV submission (empty field for zero frames)."""
    if subtask not in (1, 2):
        raise ValueError(f"subtask must be 1 or 2, got {subtask}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for key, labels in records:
        unknown = labels - valid_labels
        if unknown:
            raise ValueError(f"Invalid label(s) in submission for {key}: {sorted(unknown)}")
        sorted_labels = sorted(labels)
        if subtask == 1:
            doc_id, start, end = key
            cols = [str(doc_id), str(start), str(end)] + sorted_labels
        else:
            (image_id,) = key
            cols = [str(image_id)] + sorted_labels
        lines.append("\t".join(cols))

    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
