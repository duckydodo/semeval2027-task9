#!/usr/bin/env python3
"""Official evaluation scorer for SemEval-2027 Task 9 (Subtask 1 & Subtask 2)."""

from pathlib import Path

DATA_ROOT = Path("trialdataSemEval2027Task9")
LANGS = ("BG", "EN", "PT", "RU")
NONE_LABEL = "None"


def load_valid_labels(labels_path: Path = DATA_ROOT / "labels.txt") -> list[str]:
    """Load the 14 official framing labels."""
    return [line.strip() for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_annotations(
    path: Path, subtask: int, valid_labels: set[str]
) -> dict[tuple, set[str]]:
    """Parse and strictly validate a Subtask 1 or Subtask 2 TSV file."""
    if subtask not in (1, 2):
        raise ValueError(f"subtask must be 1 or 2, got {subtask}")

    records: dict[tuple, set[str]] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    for line_no, raw_line in enumerate(lines, start=1):
        if not raw_line.strip():
            continue
        parts = raw_line.split("\t")
        if subtask == 1:
            if len(parts) < 3:
                raise ValueError(f"{path}:{line_no}: expected >=3 tab-separated columns")
            doc_id = parts[0]
            try:
                start, end = int(parts[1]), int(parts[2])
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: invalid integer offsets") from exc
            key: tuple = (doc_id, start, end)
            raw_labels = [lbl for lbl in parts[3:] if lbl]
        else:
            if len(parts) < 1:
                raise ValueError(f"{path}:{line_no}: expected >=1 tab-separated column")
            key = (parts[0],)
            raw_labels = [lbl for lbl in parts[1:] if lbl]

        if key in records:
            raise ValueError(f"{path}:{line_no}: duplicate ID {key}")

        label_set = set(raw_labels)
        if not label_set or label_set == {NONE_LABEL} or label_set == {"-"}:
            records[key] = {NONE_LABEL}
        else:
            if NONE_LABEL in label_set:
                raise ValueError(f"{path}:{line_no}: '{NONE_LABEL}' cannot co-occur with frame labels")
            unknown = label_set - valid_labels
            if unknown:
                raise ValueError(f"{path}:{line_no}: invalid label(s): {sorted(unknown)}")
            records[key] = label_set

    return records


def compute_f1_scores(
    gold: dict[tuple, set[str]],
    pred: dict[tuple, set[str]],
    all_classes: list[str],
) -> dict[str, float]:
    """Compute multi-label Micro-F1 and Macro-F1 across all_classes (14 frames + None)."""
    if set(gold.keys()) != set(pred.keys()):
        missing = set(gold.keys()) - set(pred.keys())
        extra = set(pred.keys()) - set(gold.keys())
        raise ValueError(f"ID mismatch: missing={len(missing)}, extra={len(extra)}")

    tp_total = fp_total = fn_total = 0
    macro_f1s: list[float] = []

    for cls in all_classes:
        tp = fp = fn = 0
        for key, g_labels in gold.items():
            p_labels = pred[key]
            in_g = cls in g_labels
            in_p = cls in p_labels
            if in_g and in_p:
                tp += 1
            elif in_p and not in_g:
                fp += 1
            elif in_g and not in_p:
                fn += 1
        tp_total += tp
        fp_total += fp
        fn_total += fn

        denom = 2 * tp + fp + fn
        if denom > 0:
            macro_f1s.append(2 * tp / denom)

    micro_denom = 2 * tp_total + fp_total + fn_total
    micro_f1 = (2 * tp_total / micro_denom) if micro_denom > 0 else 0.0
    macro_f1 = sum(macro_f1s) / len(macro_f1s) if macro_f1s else 0.0
    return {"micro_f1": micro_f1, "macro_f1": macro_f1}


def evaluate_files(
    gold_path: Path, pred_path: Path, subtask: int, labels_path: Path = DATA_ROOT / "labels.txt"
) -> dict[str, float]:
    """Validate and score a prediction file against a gold file."""
    valid_list = load_valid_labels(labels_path)
    valid_set = set(valid_list)
    all_classes = valid_list + [NONE_LABEL]

    gold = parse_annotations(gold_path, subtask, valid_set)
    pred = parse_annotations(pred_path, subtask, valid_set)
    return compute_f1_scores(gold, pred, all_classes)


if __name__ == "__main__":
    valid_list = load_valid_labels()
    valid_set = set(valid_list)
    all_classes = valid_list + [NONE_LABEL]

    print("=== Scorer Self-Test on Trial Data ===")
    for lang in LANGS:
        for st, fname in ((1, "subtask-1-annotations.txt"), (2, "subtask-2-annotations.txt")):
            gold_file = DATA_ROOT / lang / fname
            gold_scores = evaluate_files(gold_file, gold_file, subtask=st)
            assert abs(gold_scores["micro_f1"] - 1.0) < 1e-9
            assert abs(gold_scores["macro_f1"] - 1.0) < 1e-9

            gold_data = parse_annotations(gold_file, st, valid_set)
            none_pred = {k: {NONE_LABEL} for k in gold_data}
            none_scores = compute_f1_scores(gold_data, none_pred, all_classes)

            print(
                f"[{lang}] ST{st} | Gold: Micro-F1={gold_scores['micro_f1']:.4f}, "
                f"Macro-F1={gold_scores['macro_f1']:.4f} | "
                f"All-None: Micro-F1={none_scores['micro_f1']:.4f}, "
                f"Macro-F1={none_scores['macro_f1']:.4f}"
            )
