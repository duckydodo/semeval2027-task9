#!/usr/bin/env python3
"""Leak-free Leave-One-Document-Out (LODO) CPU baseline for SemEval-2027 Task 9."""

from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import FeatureUnion

from dataset import (
    DATA_ROOT,
    LANGS,
    load_labels,
    load_subtask1,
    load_subtask2,
    write_submission,
)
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
            X_tr = hstack([X_tr, csr_matrix(extra_features[train_idx])])
            X_va = hstack([X_va, csr_matrix(extra_features[val_idx])])
        oof_probs[val_idx] = fit_predict_ovr(X_tr, Y[train_idx], X_va)

    return oof_probs


def tune_threshold(
    probs: np.ndarray,
    keys: list[tuple],
    gold_dict: dict[tuple, set[str]],
    label_list: list[str],
) -> tuple[float, dict[str, float], list[tuple[tuple, set[str]]]]:
    """Tune global probability threshold for Micro-F1."""
    all_classes = label_list + [NONE_LABEL]
    best_thr = 0.5
    best_scores = {"micro_f1": -1.0, "macro_f1": -1.0}
    best_preds: list[tuple[tuple, set[str]]] = []

    for thr in np.linspace(0.20, 0.70, 11):
        pred_dict: dict[tuple, set[str]] = {}
        pred_records: list[tuple[tuple, set[str]]] = []
        for i, key in enumerate(keys):
            lbls = {label_list[c] for c in range(len(label_list)) if probs[i, c] >= thr}
            pred_records.append((key, lbls))
            pred_dict[key] = lbls if lbls else {NONE_LABEL}
        scores = compute_f1_scores(gold_dict, pred_dict, all_classes)
        if scores["micro_f1"] > best_scores["micro_f1"]:
            best_scores = scores
            best_thr = float(thr)
            best_preds = pred_records

    return best_thr, best_scores, best_preds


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


def main() -> None:
    label_list = load_labels()
    valid_set = set(label_list)

    print(f"{'Lang':<4} | {'Task':<4} | {'Thr':<4} | {'Micro-F1':<8} | {'Macro-F1':<8} | {'Validated'}")
    print("-" * 55)

    for lang in LANGS:
        # Subtask 1
        st1 = load_subtask1(lang, DATA_ROOT)
        st1_texts = [f"{s.title}\n{s.text}" for s in st1]
        st1_groups = [s.doc_id for s in st1]
        st1_Y = encode_labels([s.labels for s in st1], label_list)
        st1_gold = {s.key: (s.labels if s.labels else {NONE_LABEL}) for s in st1}

        st1_probs = lodo_oof_probs(st1_texts, st1_groups, st1_Y)
        thr1, scores1, preds1 = tune_threshold(st1_probs, [s.key for s in st1], st1_gold, label_list)
        out1 = OUTPUT_DIR / f"st1_{lang}.tsv"
        write_submission(preds1, out1, subtask=1, valid_labels=valid_set)
        val1 = evaluate_files(DATA_ROOT / lang / "subtask-1-annotations.txt", out1, subtask=1)
        print(
            f"{lang:<4} | {'ST1':<4} | {thr1:<4.2f} | "
            f"{scores1['micro_f1']:<8.4f} | {scores1['macro_f1']:<8.4f} | "
            f"OK ({val1['micro_f1']:.4f})"
        )

        # Subtask 2a (article text only) & 2b (article text + ST1 frame features)
        st2 = load_subtask2(lang, DATA_ROOT, st1_samples=st1)
        st2_texts = [f"{s.title}\n{s.full_text}" for s in st2]
        st2_groups = [s.doc_id for s in st2]
        st2_Y = encode_labels([s.labels for s in st2], label_list)
        st2_gold = {s.key: (s.labels if s.labels else {NONE_LABEL}) for s in st2}

        st2a_probs = lodo_oof_probs(st2_texts, st2_groups, st2_Y)
        thr2a, scores2a, preds2a = tune_threshold(st2a_probs, [s.key for s in st2], st2_gold, label_list)
        out2a = OUTPUT_DIR / f"st2a_{lang}.tsv"
        write_submission(preds2a, out2a, subtask=2, valid_labels=valid_set)
        val2a = evaluate_files(DATA_ROOT / lang / "subtask-2-annotations.txt", out2a, subtask=2)
        print(
            f"{lang:<4} | {'ST2a':<4} | {thr2a:<4.2f} | "
            f"{scores2a['micro_f1']:<8.4f} | {scores2a['macro_f1']:<8.4f} | "
            f"OK ({val2a['micro_f1']:.4f})"
        )

        st2_extra = st1_frame_features(st2, label_list)
        st2b_probs = lodo_oof_probs(st2_texts, st2_groups, st2_Y, extra_features=st2_extra)
        thr2b, scores2b, preds2b = tune_threshold(st2b_probs, [s.key for s in st2], st2_gold, label_list)
        out2b = OUTPUT_DIR / f"st2b_{lang}.tsv"
        write_submission(preds2b, out2b, subtask=2, valid_labels=valid_set)
        val2b = evaluate_files(DATA_ROOT / lang / "subtask-2-annotations.txt", out2b, subtask=2)
        print(
            f"{lang:<4} | {'ST2b':<4} | {thr2b:<4.2f} | "
            f"{scores2b['micro_f1']:<8.4f} | {scores2b['macro_f1']:<8.4f} | "
            f"OK ({val2b['micro_f1']:.4f})"
        )


if __name__ == "__main__":
    main()
