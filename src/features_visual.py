#!/usr/bin/env python3
"""
Fast, deterministic CPU visual feature extractor for SemEval-2027 Task 9.
Extracts 512x512 normalized RGB/HSV histograms, edge density, spatial entropy,
aspect ratio, brightness/contrast stats, and central contrast/person-proxy cues,
caching results to outputs/visual_features.npz.
"""

from pathlib import Path
import numpy as np

try:
    import pillow_avif  # noqa: F401
except ImportError:
    pass

from PIL import Image, UnidentifiedImageError

DEFAULT_CACHE_PATH = Path("outputs/visual_features.npz")
FEATURE_DIM = 62


def _safe_entropy(hist: np.ndarray) -> float:
    probs = hist / (hist.sum() + 1e-12)
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def extract_single_image_features(image_path: Path) -> np.ndarray:
    """Extract a 62-dim deterministic visual feature vector for one image."""
    if not image_path.exists():
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    try:
        with Image.open(image_path) as img:
            orig_w, orig_h = img.size
            aspect_ratio = float(orig_w) / max(float(orig_h), 1.0)
            log_aspect = float(np.log(max(aspect_ratio, 1e-4)))

            rgb_img = img.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
            hsv_img = rgb_img.convert("HSV")
    except (UnidentifiedImageError, OSError):
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    rgb = np.asarray(rgb_img, dtype=np.float32) / 255.0  # (512, 512, 3)
    hsv = np.asarray(hsv_img, dtype=np.float32) / 255.0  # (512, 512, 3)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    feats: list[float] = []

    # 1. RGB histograms (8 bins x 3 = 24)
    for c in range(3):
        hist, _ = np.histogram(rgb[:, :, c], bins=8, range=(0.0, 1.0))
        feats.extend((hist / (hist.sum() + 1e-12)).tolist())

    # 2. HSV histograms (8 bins x 3 = 24)
    for c in range(3):
        hist, _ = np.histogram(hsv[:, :, c], bins=8, range=(0.0, 1.0))
        feats.extend((hist / (hist.sum() + 1e-12)).tolist())

    # 3. Edge density & spatial entropy (3)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    edge_density = float(0.5 * (np.mean(gx > 0.08) + np.mean(gy > 0.08)))
    edge_strength = float(0.5 * (np.mean(gx) + np.mean(gy)))
    gray_hist, _ = np.histogram(gray, bins=16, range=(0.0, 1.0))
    spatial_entropy = _safe_entropy(gray_hist)
    feats.extend([edge_density, edge_strength, spatial_entropy])

    # 4. Aspect ratio & brightness/contrast stats (6)
    feats.extend([
        aspect_ratio,
        log_aspect,
        float(np.mean(gray)),
        float(np.std(gray)),
        float(np.mean(hsv[:, :, 1])),
        float(np.std(hsv[:, :, 1])),
    ])

    # 5. Face/person-proxy central contrast cues (5)
    center_gray = gray[128:384, 128:384]
    center_sat = hsv[128:384, 128:384, 1]
    center_hue = hsv[128:384, 128:384, 0]
    skin_proxy = float(np.mean((center_hue <= 0.12) & (center_sat >= 0.15) & (center_sat <= 0.75)))
    feats.extend([
        float(np.mean(center_gray) - np.mean(gray)),
        float(np.std(center_gray) - np.std(gray)),
        float(np.mean(center_sat) - np.mean(hsv[:, :, 1])),
        float(np.std(center_gray)),
        skin_proxy,
    ])

    return np.asarray(feats, dtype=np.float32)


def extract_visual_features(
    image_paths: list[Path],
    cache_path: Path = DEFAULT_CACHE_PATH,
) -> np.ndarray:
    """
    Extract (N, FEATURE_DIM) visual features for a list of image paths,
    using an .npz cache to avoid recomputing already-seen images.
    """
    cache: dict[str, np.ndarray] = {}
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as data:
            for k in data.files:
                cache[k] = data[k]

    updated = False
    out = np.zeros((len(image_paths), FEATURE_DIM), dtype=np.float32)
    for i, p in enumerate(image_paths):
        key = str(p)
        if key not in cache:
            cache[key] = extract_single_image_features(p)
            updated = True
        out[i] = cache[key]

    if updated:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **cache)

    return out
