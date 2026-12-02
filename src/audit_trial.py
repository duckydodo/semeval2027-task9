#!/usr/bin/env python3
"""Audit SemEval-2027 Task 9 trial data, character/byte offsets, and label stats."""

from collections import Counter
from pathlib import Path

DATA_ROOT = Path("trialdataSemEval2027Task9")
LANGS = ("BG", "EN", "PT", "RU")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".gif")


def load_labels(path: Path) -> list[str]:
    """Load valid framing labels from labels.txt."""
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def audit_subtask1(lang: str, valid_labels: set[str]) -> dict[str, set[str]]:
    """Audit Subtask 1 annotations and offset indexing; return doc_id -> union of frames."""
    lang_dir = DATA_ROOT / lang
    st1_path = lang_dir / "subtask-1-annotations.txt"
    st1_para_path = lang_dir / "subtask-1-annotations-with-paragraphs.txt"
    raw_dir = lang_dir / "raw-documents"

    st1_rows = st1_path.read_text(encoding="utf-8").splitlines()
    st1_para_rows = st1_para_path.read_text(encoding="utf-8").splitlines()

    char_exact = 0
    char_norm_exact = 0
    byte_exact = 0
    mismatches = 0
    unlabeled_count = 0
    invalid_labels: list[str] = []
    crlf_files = 0
    lf_only_files = 0
    doc_frames: dict[str, set[str]] = {}

    # Check raw document newline styles
    for txt_file in sorted(raw_dir.glob("*.txt")):
        raw_bytes = txt_file.read_bytes()
        if b"\r\n" in raw_bytes:
            crlf_files += 1
        else:
            lf_only_files += 1

    for idx, line in enumerate(st1_para_rows):
        parts = line.split("\t")
        doc_id = parts[0]
        start, end = int(parts[1]), int(parts[2])
        para_text = parts[-1]
        labels = [lbl for lbl in parts[3:-1] if lbl]

        if not labels:
            unlabeled_count += 1
        for lbl in labels:
            if lbl not in valid_labels:
                invalid_labels.append(f"{doc_id}:{start}-{end}:{lbl}")
            doc_frames.setdefault(doc_id, set()).add(lbl)
        doc_frames.setdefault(doc_id, set())

        raw_path = raw_dir / doc_id
        with open(raw_path, "r", encoding="utf-8", newline="") as f:
            raw_text = f.read()
        raw_norm = raw_text.replace("\r\n", "\n")
        raw_bytes = raw_path.read_bytes()

        if raw_text[start:end] == para_text:
            char_exact += 1
        elif raw_norm[start:end] == para_text:
            char_norm_exact += 1
        elif raw_bytes[start:end].decode("utf-8", errors="replace") == para_text:
            byte_exact += 1
        else:
            mismatches += 1
            if mismatches <= 3:
                print(f"  [MISMATCH] {lang} {doc_id} [{start}:{end}]")
                print(f"    raw_text[s:e]: {raw_text[start:end]!r}")
                print(f"    para_text    : {para_text!r}")

    print(f"[{lang}] Subtask 1:")
    print(f"  rows: st1={len(st1_rows)}, st1_with_para={len(st1_para_rows)}")
    print(f"  raw-documents newlines: CRLF={crlf_files}, LF-only={lf_only_files}")
    print(
        f"  offset matches: char_exact={char_exact}, "
        f"char_norm_exact={char_norm_exact}, byte_exact={byte_exact}, mismatches={mismatches}"
    )
    print(f"  unlabeled (None) paragraphs: {unlabeled_count}")
    if invalid_labels:
        print(f"  INVALID labels: {invalid_labels}")
    return doc_frames


def audit_subtask2(
    lang: str, valid_labels: set[str], doc_frames: dict[str, set[str]]
) -> None:
    """Audit Subtask 2 image-article pairing, label stats, and image-vs-article Jaccard."""
    lang_dir = DATA_ROOT / lang
    st2_path = lang_dir / "subtask-2-annotations.txt"
    raw_dir = lang_dir / "raw-documents"

    rows = [line for line in st2_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    label_counts: Counter[str] = Counter()
    total_labels = 0
    none_count = 0
    jaccards: list[float] = []
    missing_images: list[str] = []
    missing_articles: list[str] = []

    for line in rows:
        parts = line.split("\t")
        img_name = parts[0]
        labels = [lbl for lbl in parts[1:] if lbl]

        img_path = raw_dir / img_name
        if not img_path.exists():
            missing_images.append(img_name)

        stem = Path(img_name).stem
        ext = Path(img_name).suffix.lower()
        if ext not in IMAGE_EXTS:
            print(f"  [WARN] Unexpected image extension: {img_name}")

        article_name = f"{stem}.txt"
        article_path = raw_dir / article_name
        if not article_path.exists():
            missing_articles.append(article_name)

        if not labels:
            none_count += 1
        else:
            for lbl in labels:
                if lbl not in valid_labels:
                    print(f"  [INVALID] {lang} {img_name}: {lbl}")
                label_counts[lbl] += 1
                total_labels += 1

        img_set = set(labels)
        art_set = doc_frames.get(article_name, set())
        union = img_set | art_set
        jaccard = len(img_set & art_set) / len(union) if union else 1.0
        jaccards.append(jaccard)

    n = len(rows)
    cardinality = total_labels / n if n else 0.0
    none_rate = none_count / n if n else 0.0
    mean_jaccard = sum(jaccards) / len(jaccards) if jaccards else 0.0

    print(f"[{lang}] Subtask 2:")
    print(
        f"  images={n}, missing_images={len(missing_images)}, "
        f"missing_articles={len(missing_articles)}"
    )
    print(
        f"  multi-label cardinality={cardinality:.2f}, "
        f"None-label rate={none_rate:.2%} ({none_count}/{n}), "
        f"mean image-vs-article Jaccard={mean_jaccard:.4f}"
    )
    print(f"  label frequencies: {dict(label_counts.most_common())}")


def main() -> None:
    labels_path = DATA_ROOT / "labels.txt"
    valid_labels = set(load_labels(labels_path))
    print(f"Loaded {len(valid_labels)} valid labels from {labels_path}\n")

    for lang in LANGS:
        doc_frames = audit_subtask1(lang, valid_labels)
        audit_subtask2(lang, valid_labels, doc_frames)
        print()


if __name__ == "__main__":
    main()
