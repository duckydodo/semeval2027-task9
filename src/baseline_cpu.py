#!/usr/bin/env python3
"""
Leak-free Leave-One-Document-Out (LODO) CPU baseline for SemEval-2027 Task 9.
Supports both monolingual LODO and multilingual pooled LODO (BG + EN + PT + RU),
fusing TF-IDF text features, CPU visual features (512x512), and ST1 frame distributions,
with per-class OOF threshold tuning and a minimum positive-prediction guard.
"""

from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler

from dataset import (
    DATA_ROOT,
    LANGS,
    load_labels,
    load_subtask1,
    load_subtask2,
    write_submission,
)
from features_visual import extract_visual_features
from scorer import NONE_LABEL, compute_f1_scores, evaluate_files

OUTPUT_DIR = Path("outputs")


def build_vectorizer() -> FeatureUnion:
    """Build combined word + char_wb TF-IDF vectorizer."""
    return FeatureUnion(
        [
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)),
        ]
    )


def encode_labels(label_sets: list[set[str]], label_list: list[str]) -> np.ndarray:
    """Convert list of label sets to binary indicator matrix."""
    idx = {lbl: i for i, lbl in enumerate(label_list)}
    Y = np.zeros((len(label_sets), len(label_list)), dtype=np.int32)
    for row_i, lbls in enumerate(label_sets):
        for lbl in lbls:
            if lbl in idx:
                Y[row_i, idx[lbl]] = 1
    return Y


def fit_predict_ovr(X_train, Y_train: np.ndarray, X_val) -> np.ndarray:
    """Fit per-class LogisticRegression, returning 0.0 for constant-zero classes."""
    n_classes = Y_train.shape[1]
    probs = np.zeros((X_val.shape[0], n_classes), dtype=np.float64)
    for c in range(n_classes):
        y_c = Y_train[:, c]
        if y_c.sum() == 0:
            continue
        if y_c.sum() == len(y_c):
            probs[:, c] = 1.0
            continue
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)
        clf.fit(X_train, y_c)
        probs[:, c] = clf.predict_proba(X_val)[:, 1]
    return probs


def lodo_oof_probs(
    texts: list[str],
    groups: list[str],
    Y: np.ndarray,
    extra_features: np.ndarray | None = None,
) -> np.ndarray:
    """Run Leave-One-Document-Out CV and return out-of-fold probabilities."""
    logo = LeaveOneGroupOut()
    oof_probs = np.zeros_like(Y, dtype=np.float64)
    groups_arr = np.array(groups)

    for train_idx, val_idx in logo.split(texts, Y, groups=groups_arr):
        vec = build_vectorizer()
        X_tr = vec.fit_transform([texts[i] for i in train_idx])
        X_va = vec.transform([texts[i] for i in val_idx])
        if extra_features is not None:
            scaler = StandardScaler()
            ex_tr = scaler.fit_transform(extra_features[train_idx])
            ex_va = scaler.transform(extra_features[val_idx])
            X_tr = hstack([X_tr, csr_matrix(ex_tr)])
            X_va = hstack([X_va, csr_matrix(ex_va)])
        oof_probs[val_idx] = fit_predict_ovr(X_tr, Y[train_idx], X_va)

    return oof_probs


def tune_per_class_thresholds(
    probs: np.ndarray,
    Y: np.ndarray,
    keys: list[tuple],
    gold_dict: dict[tuple, set[str]],
    label_list: list[str],
    min_pos_guard: int = 1,
) -> tuple[np.ndarray, dict[str, float], list[tuple[tuple, set[str]]]]:
    """
    Tune per-class probability thresholds on OOF probabilities to maximize
    per-class F1, with a minimum positive-prediction guard for sparse classes.
    """
    n_classes = len(label_list)
    thresholds = np.full(n_classes, 0.5, dtype=np.float64)
    grid = np.linspace(0.20, 0.75, 12)

    for c in range(n_classes):
        y_true = Y[:, c]
        if y_true.sum() == 0:
            continue
        best_f1 = -1.0
        best_thr = 0.5
        for thr in grid:
            y_pred = (probs[:, c] >= thr).astype(np.int32)
            if y_pred.sum() < min_pos_guard:
                continue
            tp = int(np.sum((y_pred == 1) & (y_true == 1)))
            fp = int(np.sum((y_pred == 1) & (y_true == 0)))
            fn = int(np.sum((y_pred == 0) & (y_true == 1)))
            f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_thr = float(thr)
        thresholds[c] = best_thr

    pred_dict: dict[tuple, set[str]] = {}
    pred_records: list[tuple[tuple, set[str]]] = []
    for i, key in enumerate(keys):
        lbls = {label_list[c] for c in range(n_classes) if probs[i, c] >= thresholds[c]}
        pred_records.append((key, lbls))
        pred_dict[key] = lbls if lbls else {NONE_LABEL}

    all_classes = label_list + [NONE_LABEL]
    scores = compute_f1_scores(gold_dict, pred_dict, all_classes)
    return thresholds, scores, pred_records


def st1_frame_features(samples, label_list: list[str]) -> np.ndarray:
    """Compute normalized Subtask 1 frame frequency vector per Subtask 2 sample."""
    idx = {lbl: i for i, lbl in enumerate(label_list)}
    feats = np.zeros((len(samples), len(label_list)), dtype=np.float64)
    for i, s in enumerate(samples):
        if not s.st1_frames:
            continue
        for para_lbls in s.st1_frames:
            for lbl in para_lbls:
                if lbl in idx:
                    feats[i, idx[lbl]] += 1.0
        feats[i] /= len(s.st1_frames)
    return feats


def run_monolingual_lodo(label_list: list[str]) -> dict[tuple[str, str], dict[str, float]]:
    """Run monolingual LODO CV per language and return {(lang, task): scores}."""
    results: dict[tuple[str, str], dict[str, float]] = {}
    for lang in LANGS:
        st1 = load_subtask1(lang, DATA_ROOT)
        st1_texts = [f"{s.title}\n{s.text}" for s in st1]
        st1_groups = [s.doc_id for s in st1]
        st1_Y = encode_labels([s.labels for s in st1], label_list)
        st1_gold = {s.key: (s.labels if s.labels else {NONE_LABEL}) for s in st1}
        st1_probs = lodo_oof_probs(st1_texts, st1_groups, st1_Y)
        _, scores1, _ = tune_per_class_thresholds(st1_probs, st1_Y, [s.key for s in st1], st1_gold, label_list)
        results[(lang, "ST1")] = scores1

        st2 = load_subtask2(lang, DATA_ROOT, st1_samples=st1)
        st2_texts = [f"{s.title}\n{s.full_text}" for s in st2]
        st2_groups = [s.doc_id for s in st2]
        st2_Y = encode_labels([s.labels for s in st2], label_list)
        st2_gold = {s.key: (s.labels if s.labels else {NONE_LABEL}) for s in st2}
        vis_feats = extract_visual_features([s.image_path for s in st2])

        st2a_probs = lodo_oof_probs(st2_texts, st2_groups, st2_Y, extra_features=vis_feats)
        _, scores2a, _ = tune_per_class_thresholds(st2a_probs, st2_Y, [s.key for s in st2], st2_gold, label_list)
        results[(lang, "ST2a")] = scores2a

        st2_extra = np.hstack([vis_feats, st1_frame_features(st2, label_list)])
        st2b_probs = lodo_oof_probs(st2_texts, st2_groups, st2_Y, extra_features=st2_extra)
        _, scores2b, _ = tune_per_class_thresholds(st2b_probs, st2_Y, [s.key for s in st2], st2_gold, label_list)
        results[(lang, "ST2b")] = scores2b

    return results


def run_pooled_lodo(label_list: list[str]) -> dict[tuple[str, str], dict[str, float]]:
    """Run multilingual pooled LODO CV across BG+EN+PT+RU and write submissions."""
    valid_set = set(label_list)
    all_classes = label_list + [NONE_LABEL]
    results: dict[tuple[str, str], dict[str, float]] = {}

    # Gather ST1 & ST2 across all languages
    st1_all, st1_langs = [], []
    st2_all, st2_langs = [], []
    for lang in LANGS:
        st1 = load_subtask1(lang, DATA_ROOT)
        st2 = load_subtask2(lang, DATA_ROOT, st1_samples=st1)
        st1_all.extend(st1)
        st1_langs.extend([lang] * len(st1))
        st2_all.extend(st2)
        st2_langs.extend([lang] * len(st2))

    # --- Subtask 1 Pooled ---
    st1_texts = [f"{s.title}\n{s.text}" for s in st1_all]
    st1_groups = [f"{lg}_{s.doc_id}" for lg, s in zip(st1_langs, st1_all)]
    st1_Y = encode_labels([s.labels for s in st1_all], label_list)
    st1_gold = {s.key: (s.labels if s.labels else {NONE_LABEL}) for s in st1_all}
    st1_probs = lodo_oof_probs(st1_texts, st1_groups, st1_Y)
    _, st1_overall, st1_preds = tune_per_class_thresholds(
        st1_probs, st1_Y, [s.key for s in st1_all], st1_gold, label_list
    )
    results[("ALL", "ST1")] = st1_overall

    for lang in LANGS:
        idx = [i for i, lg in enumerate(st1_langs) if lg == lang]
        lang_preds = [st1_preds[i] for i in idx]
        out1 = OUTPUT_DIR / f"st1_{lang}.tsv"
        write_submission(lang_preds, out1, subtask=1, valid_labels=valid_set)
        results[(lang, "ST1")] = evaluate_files(DATA_ROOT / lang / "subtask-1-annotations.txt", out1, subtask=1)

    # --- Subtask 2a & 2b Pooled (with visual features) ---
    st2_texts = [f"{s.title}\n{s.full_text}" for s in st2_all]
    st2_groups = [f"{lg}_{s.doc_id}" for lg, s in zip(st2_langs, st2_all)]
    st2_Y = encode_labels([s.labels for s in st2_all], label_list)
    st2_gold = {s.key: (s.labels if s.labels else {NONE_LABEL}) for s in st2_all}
    vis_feats = extract_visual_features([s.image_path for s in st2_all])

    st2a_probs = lodo_oof_probs(st2_texts, st2_groups, st2_Y, extra_features=vis_feats)
    _, st2a_overall, st2a_preds = tune_per_class_thresholds(
        st2a_probs, st2_Y, [s.key for s in st2_all], st2_gold, label_list
    )
    results[("ALL", "ST2a")] = st2a_overall

    st2_extra = np.hstack([vis_feats, st1_frame_features(st2_all, label_list)])
    st2b_probs = lodo_oof_probs(st2_texts, st2_groups, st2_Y, extra_features=st2_extra)
    _, st2b_overall, st2b_preds = tune_per_class_thresholds(
        st2b_probs, st2_Y, [s.key for s in st2_all], st2_gold, label_list
    )
    results[("ALL", "ST2b")] = st2b_overall

    for lang in LANGS:
        idx = [i for i, lg in enumerate(st2_langs) if lg == lang]
        out2a = OUTPUT_DIR / f"st2a_{lang}.tsv"
        write_submission([st2a_preds[i] for i in idx], out2a, subtask=2, valid_labels=valid_set)
        results[(lang, "ST2a")] = evaluate_files(DATA_ROOT / lang / "subtask-2-annotations.txt", out2a, subtask=2)

        out2b = OUTPUT_DIR / f"st2b_{lang}.tsv"
        write_submission([st2b_preds[i] for i in idx], out2b, subtask=2, valid_labels=valid_set)
        results[(lang, "ST2b")] = evaluate_files(DATA_ROOT / lang / "subtask-2-annotations.txt", out2b, subtask=2)

    return results


def main() -> None:
    label_list = load_labels()
    mono = run_monolingual_lodo(label_list)
    pooled = run_pooled_lodo(label_list)

    print(f"{'Lang':<4} | {'Task':<4} | {'Mono Micro':<10} | {'Pool Micro':<10} | {'Mono Macro':<10} | {'Pool Macro':<10}")
    print("-" * 64)
    for lang in LANGS:
        for task in ("ST1", "ST2a", "ST2b"):
            m = mono[(lang, task)]
            p = pooled[(lang, task)]
            print(
                f"{lang:<4} | {task:<4} | "
                f"{m['micro_f1']:<10.4f} | {p['micro_f1']:<10.4f} | "
                f"{m['macro_f1']:<10.4f} | {p['macro_f1']:<10.4f}"
            )
    print("-" * 64)
    for task in ("ST1", "ST2a", "ST2b"):
        p = pooled[("ALL", task)]
        print(f"{'ALL':<4} | {task:<4} | {'—':<10} | {p['micro_f1']:<10.4f} | {'—':<10} | {p['macro_f1']:<10.4f}")


if __name__ == "__main__":
    main()
