#!/usr/bin/env python3
"""Local CPU embedding probe, OOF threshold calibration, and GPU+CPU ensemble."""

import json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize

from dataset import DATA_ROOT, LANGS, load_labels, load_subtask1, load_subtask2, write_submission
from features_visual import extract_single_image_features
from scorer import NONE_LABEL, compute_f1_scores, evaluate_files

ARTIFACTS_DIR = Path("outputs/artifacts")
CAL_SUB_DIR = Path("outputs/calibrated_submissions")


def encode_y(meta: list[dict], label_list: list[str]) -> np.ndarray:
    idx = {l: i for i, l in enumerate(label_list)}
    Y = np.zeros((len(meta), len(label_list)), dtype=np.int32)
    for i, m in enumerate(meta):
        for l in m["labels"]:
            if l in idx:
                Y[i, idx[l]] = 1
    return Y


def fit_predict_ovr(X_tr: np.ndarray, Y_tr: np.ndarray, X_va: np.ndarray) -> np.ndarray:
    probs = np.zeros((X_va.shape[0], Y_tr.shape[1]), dtype=np.float64)
    for c in range(Y_tr.shape[1]):
        y_c = Y_tr[:, c]
        if y_c.sum() == 0:
            continue
        if y_c.sum() == len(y_c):
            probs[:, c] = 1.0
            continue
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)
        clf.fit(X_tr, y_c)
        probs[:, c] = clf.predict_proba(X_va)[:, 1]
    return probs


def lodo_dense_probe(X: np.ndarray, Y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    logo = LeaveOneGroupOut()
    oof = np.zeros_like(Y, dtype=np.float64)
    for tr, va in logo.split(X, Y, groups=groups):
        oof[va] = fit_predict_ovr(X[tr], Y[tr], X[va])
    return oof


def lodo_tfidf_probe(texts: list[str], Y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    logo = LeaveOneGroupOut()
    oof = np.zeros_like(Y, dtype=np.float64)
    for tr, va in logo.split(texts, Y, groups=groups):
        vec = FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)),
        ])
        X_tr = vec.fit_transform([texts[i] for i in tr])
        X_va = vec.transform([texts[i] for i in va])
        oof[va] = fit_predict_ovr(X_tr, Y[tr], X_va)
    return oof


def calibrate_thresholds(
    probs: np.ndarray,
    Y: np.ndarray,
    label_list: list[str],
    min_pos_guard: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Tune per-class thresholds on OOF probs with a min_pos_guard against all-None collapse."""
    n_classes = len(label_list)
    thrs = np.full(n_classes, 0.45, dtype=np.float64)
    for c in range(n_classes):
        y_c = Y[:, c]
        if y_c.sum() == 0:
            continue
        best_t, best_f1 = 0.45, -1.0
        for t in np.linspace(0.25, 0.70, 10):
            pred_c = probs[:, c] >= t
            tp = int(np.sum(pred_c & (y_c == 1)))
            fp = int(np.sum(pred_c & (y_c == 0)))
            fn = int(np.sum((~pred_c) & (y_c == 1)))
            denom = 2 * tp + fp + fn
            f1 = (2 * tp / denom) if denom > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(t)
        thrs[c] = best_t

    preds_bin = (probs >= thrs[None, :]).astype(np.int32)
    for i in range(len(preds_bin)):
        if preds_bin[i].sum() == 0 and probs[i].max() >= min_pos_guard:
            preds_bin[i, int(np.argmax(probs[i]))] = 1
    return preds_bin, thrs


def score_subset(
    preds_bin: np.ndarray,
    keys: list[tuple],
    gold_dict: dict[tuple, set[str]],
    label_list: list[str],
    indices: list[int],
) -> dict[str, float]:
    all_classes = label_list + [NONE_LABEL]
    sub_gold = {keys[i]: gold_dict[keys[i]] for i in indices}
    sub_pred = {}
    for i in indices:
        lbls = {label_list[c] for c in range(len(label_list)) if preds_bin[i, c] == 1}
        sub_pred[keys[i]] = lbls if lbls else {NONE_LABEL}
    return compute_f1_scores(sub_gold, sub_pred, all_classes)


def compress_st1_prior(
    st1_meta: list[dict],
    st1_scores: np.ndarray,
    st2_meta: list[dict],
    st2_Y: np.ndarray,
    st2_groups: np.ndarray,
    n_labels: int,
) -> np.ndarray:
    doc_map: dict[tuple[str, str], list[np.ndarray]] = {}
    for m, row in zip(st1_meta, st1_scores):
        doc_map.setdefault((m["lang"], m["doc_id"]), []).append(row)
    raw_prior = np.array(
        [np.mean(doc_map.get((m["lang"], m["doc_id"]), [np.zeros(n_labels)]), axis=0) for m in st2_meta],
        dtype=np.float64,
    )
    ridge_prior = np.zeros_like(st2_Y, dtype=np.float64)
    logo = LeaveOneGroupOut()
    for tr, va in logo.split(raw_prior, st2_Y, groups=st2_groups):
        reg = Ridge(alpha=10.0)
        reg.fit(raw_prior[tr], st2_Y[tr])
        ridge_prior[va] = np.clip(reg.predict(raw_prior[va]), 0.0, 1.0)
    return ridge_prior


def main() -> None:
    label_list = load_labels()
    valid_set = set(label_list)

    st1_meta = json.loads((ARTIFACTS_DIR / "st1_meta.json").read_text(encoding="utf-8"))
    st2_meta = json.loads((ARTIFACTS_DIR / "st2_meta.json").read_text(encoding="utf-8"))
    st1_emb = normalize(np.load(ARTIFACTS_DIR / "st1_text_emb.npy").astype(np.float64))
    st2_text_emb = normalize(np.load(ARTIFACTS_DIR / "st2_text_emb.npy").astype(np.float64))
    st2_img_emb = normalize(np.load(ARTIFACTS_DIR / "st2_siglip_emb.npy").astype(np.float64))
    st1_oof_mlp = np.load(ARTIFACTS_DIR / "st1_oof.npy").astype(np.float64)
    st2_oof_mlp = np.load(ARTIFACTS_DIR / "st2_oof.npy").astype(np.float64)

    st1_Y = encode_y(st1_meta, label_list)
    st2_Y = encode_y(st2_meta, label_list)
    st1_groups = np.array([f"{m['lang']}_{m['doc_id']}" for m in st1_meta])
    st2_groups = np.array([f"{m['lang']}_{m['doc_id']}" for m in st2_meta])

    # Load raw texts & visual features aligned with metadata
    st1_raw_map, st2_raw_map = {}, {}
    for lang in LANGS:
        for s in load_subtask1(lang, DATA_ROOT):
            st1_raw_map[(lang, s.key)] = f"{s.title}\n{s.text}"
        for s in load_subtask2(lang, DATA_ROOT):
            st2_raw_map[(lang, s.key)] = f"{s.title}\n{s.full_text}"

    st1_texts = [st1_raw_map[(m["lang"], tuple(m["key"]))] for m in st1_meta]
    st2_texts = [st2_raw_map[(m["lang"], tuple(m["key"]))] for m in st2_meta]
    vis_feats = normalize(np.vstack([extract_single_image_features(Path(m["image_path"])) for m in st2_meta]))

    # Subtask 1 probes
    st1_cpu_probs = lodo_tfidf_probe(st1_texts, st1_Y, st1_groups)
    st1_emb_probs = lodo_dense_probe(st1_emb, st1_Y, st1_groups)
    st1_ens_probs = 0.5 * st1_emb_probs + 0.5 * st1_cpu_probs

    st1_cpu_bin, _ = calibrate_thresholds(st1_cpu_probs, st1_Y, label_list)
    st1_mlp_bin = (st1_oof_mlp >= 0.40).astype(np.int32)
    st1_ens_bin, _ = calibrate_thresholds(st1_ens_probs, st1_Y, label_list)

    # Subtask 2a probes
    st2_cpu_probs = lodo_tfidf_probe(st2_texts, st2_Y, st2_groups)
    st2a_X = normalize(np.hstack([st2_img_emb, st2_text_emb, vis_feats]))
    st2a_emb_probs = lodo_dense_probe(st2a_X, st2_Y, st2_groups)
    st2a_ens_probs = 0.65 * st2a_emb_probs + 0.35 * st2_cpu_probs

    st2_cpu_bin, _ = calibrate_thresholds(st2_cpu_probs, st2_Y, label_list)
    st2_mlp_bin = (st2_oof_mlp >= 0.40).astype(np.int32)
    st2a_ens_bin, _ = calibrate_thresholds(st2a_ens_probs, st2_Y, label_list)

    # Subtask 2b probes (OOF ST1 prior vs Gold ST1 prior)
    oof_prior = compress_st1_prior(st1_meta, st1_ens_probs, st2_meta, st2_Y, st2_groups, len(label_list))
    gold_prior = compress_st1_prior(st1_meta, st1_Y.astype(np.float64), st2_meta, st2_Y, st2_groups, len(label_list))

    st2b_oof_X = normalize(np.hstack([st2_img_emb, st2_text_emb, oof_prior]))
    st2b_gold_X = normalize(np.hstack([st2_img_emb, st2_text_emb, gold_prior]))
    st2b_oof_probs = 0.65 * lodo_dense_probe(st2b_oof_X, st2_Y, st2_groups) + 0.35 * st2_cpu_probs
    st2b_gold_probs = 0.65 * lodo_dense_probe(st2b_gold_X, st2_Y, st2_groups) + 0.35 * st2_cpu_probs

    st2b_oof_bin, _ = calibrate_thresholds(st2b_oof_probs, st2_Y, label_list)
    st2b_gold_bin, _ = calibrate_thresholds(st2b_gold_probs, st2_Y, label_list)

    # Print comparison table
    st1_keys = [tuple(m["key"]) for m in st1_meta]
    st2_keys = [tuple(m["key"]) for m in st2_meta]
    st1_gold = {tuple(m["key"]): (set(m["labels"]) if m["labels"] else {NONE_LABEL}) for m in st1_meta}
    st2_gold = {tuple(m["key"]): (set(m["labels"]) if m["labels"] else {NONE_LABEL}) for m in st2_meta}

    print(f"{'Task':<5} | {'Lang':<4} | {'CPU Base':<15} | {'Raw GPU MLP':<15} | {'Calib GPU+CPU':<15}")
    print("-" * 66)
    for lang in list(LANGS) + ["ALL"]:
        idx1 = [i for i, m in enumerate(st1_meta) if lang == "ALL" or m["lang"] == lang]
        s_cpu = score_subset(st1_cpu_bin, st1_keys, st1_gold, label_list, idx1)
        s_mlp = score_subset(st1_mlp_bin, st1_keys, st1_gold, label_list, idx1)
        s_ens = score_subset(st1_ens_bin, st1_keys, st1_gold, label_list, idx1)
        print(
            f"{'ST1':<5} | {lang:<4} | "
            f"{s_cpu['micro_f1']:.4f}/{s_cpu['macro_f1']:.4f}   | "
            f"{s_mlp['micro_f1']:.4f}/{s_mlp['macro_f1']:.4f}   | "
            f"{s_ens['micro_f1']:.4f}/{s_ens['macro_f1']:.4f}"
        )

    print("-" * 66)
    for lang in list(LANGS) + ["ALL"]:
        idx2 = [i for i, m in enumerate(st2_meta) if lang == "ALL" or m["lang"] == lang]
        s_cpu = score_subset(st2_cpu_bin, st2_keys, st2_gold, label_list, idx2)
        s_mlp = score_subset(st2_mlp_bin, st2_keys, st2_gold, label_list, idx2)
        s_ens = score_subset(st2a_ens_bin, st2_keys, st2_gold, label_list, idx2)
        print(
            f"{'ST2a':<5} | {lang:<4} | "
            f"{s_cpu['micro_f1']:.4f}/{s_cpu['macro_f1']:.4f}   | "
            f"{s_mlp['micro_f1']:.4f}/{s_mlp['macro_f1']:.4f}   | "
            f"{s_ens['micro_f1']:.4f}/{s_ens['macro_f1']:.4f}"
        )

    print("-" * 66)
    for lang in list(LANGS) + ["ALL"]:
        idx2 = [i for i, m in enumerate(st2_meta) if lang == "ALL" or m["lang"] == lang]
        s_oof = score_subset(st2b_oof_bin, st2_keys, st2_gold, label_list, idx2)
        s_gld = score_subset(st2b_gold_bin, st2_keys, st2_gold, label_list, idx2)
        print(
            f"{'ST2b':<5} | {lang:<4} | "
            f"OOF-ST1: {s_oof['micro_f1']:.4f}/{s_oof['macro_f1']:.4f} | "
            f"Gold-ST1: {s_gld['micro_f1']:.4f}/{s_gld['macro_f1']:.4f}"
        )

    # Export and validate calibrated submissions
    CAL_SUB_DIR.mkdir(parents=True, exist_ok=True)
    for lang in LANGS:
        idx1 = [i for i, m in enumerate(st1_meta) if m["lang"] == lang]
        recs1 = [(st1_keys[i], {label_list[c] for c in range(len(label_list)) if st1_ens_bin[i, c] == 1}) for i in idx1]
        p1 = CAL_SUB_DIR / f"st1_{lang}.txt"
        write_submission(recs1, p1, subtask=1, valid_labels=valid_set)
        evaluate_files(DATA_ROOT / lang / "subtask-1-annotations.txt", p1, subtask=1)

        idx2 = [i for i, m in enumerate(st2_meta) if m["lang"] == lang]
        recs2a = [(st2_keys[i], {label_list[c] for c in range(len(label_list)) if st2a_ens_bin[i, c] == 1}) for i in idx2]
        p2a = CAL_SUB_DIR / f"st2a_{lang}.txt"
        write_submission(recs2a, p2a, subtask=2, valid_labels=valid_set)
        evaluate_files(DATA_ROOT / lang / "subtask-2-annotations.txt", p2a, subtask=2)

        recs2b = [(st2_keys[i], {label_list[c] for c in range(len(label_list)) if st2b_oof_bin[i, c] == 1}) for i in idx2]
        p2b = CAL_SUB_DIR / f"st2b_{lang}.txt"
        write_submission(recs2b, p2b, subtask=2, valid_labels=valid_set)
        evaluate_files(DATA_ROOT / lang / "subtask-2-annotations.txt", p2b, subtask=2)

    print(f"\nValidated and exported calibrated submissions to {CAL_SUB_DIR}/")


if __name__ == "__main__":
    main()
