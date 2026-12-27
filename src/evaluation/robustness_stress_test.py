"""Automated Robustness Stress-Testing against Evasion & Social-Media Compression."""

from typing import Callable, Dict, List, Tuple
import cv2
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from src.utils.sample_generator import _draw_synthetic_face
from src.vision.visual_detector import VisualDeepfakeDetector


def apply_jpeg_compression(rgb: np.ndarray, quality: int) -> np.ndarray:
    """Simulate JPEG/social-media re-encoding at a given quality factor."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return rgb
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)


def apply_gaussian_blur(rgb: np.ndarray, ksize: int = 5) -> np.ndarray:
    return cv2.GaussianBlur(rgb, (ksize, ksize), 0)


def apply_gaussian_noise(rgb: np.ndarray, sigma: float = 12.0) -> np.ndarray:
    rng = np.random.default_rng(7)
    noisy = rgb.astype(np.float32) + rng.normal(0, sigma, rgb.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def run_robustness_matrix(n_per_class: int = 20) -> List[Dict[str, object]]:
    """
    Compare detection Accuracy & ROC-AUC across common evasion attacks
    with Adaptive Resilience Engine OFF vs ON.
    """
    rng = np.random.default_rng(303)
    detector = VisualDeepfakeDetector(use_pretrained=False)

    dataset = []
    for label in (0, 1):
        is_fake = bool(label == 1)
        for _ in range(n_per_class):
            bgr = _draw_synthetic_face(
                pulse_offset=float(rng.uniform(-1.0, 1.0)),
                mouth_open=float(rng.uniform(0.1, 0.85)),
                is_deepfake=is_fake,
                rng=rng,
            )
            dataset.append((cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), label))

    attacks: List[Tuple[str, Callable[[np.ndarray], np.ndarray]]] = [
        ("Clean (Uncompressed)", lambda x: x),
        ("JPEG Q=80 (Standard Web)", lambda x: apply_jpeg_compression(x, 80)),
        ("JPEG Q=50 (WhatsApp/Social)", lambda x: apply_jpeg_compression(x, 50)),
        ("JPEG Q=25 (Heavy Compression)", lambda x: apply_jpeg_compression(x, 25)),
        ("Gaussian Blur (k=5)", lambda x: apply_gaussian_blur(x, 5)),
        ("Gaussian Noise (sigma=12)", lambda x: apply_gaussian_noise(x, 12.0)),
    ]

    rows: List[Dict[str, object]] = []
    for attack_name, fn in attacks:
        y_true = [lbl for _, lbl in dataset]
        scores_off = []
        scores_on = []
        for img, _ in dataset:
            attacked = fn(img)
            scores_off.append(detector.predict_frames([attacked], apply_resilience=False).ensemble_fake_prob)
            scores_on.append(detector.predict_frames([attacked], apply_resilience=True).ensemble_fake_prob)

        acc_off = accuracy_score(y_true, [1 if s >= 0.5 else 0 for s in scores_off])
        acc_on = accuracy_score(y_true, [1 if s >= 0.5 else 0 for s in scores_on])
        auc_off = roc_auc_score(y_true, scores_off)
        auc_on = roc_auc_score(y_true, scores_on)

        rows.append({
            "Perturbation": attack_name,
            "Acc (Baseline)": round(float(acc_off), 3),
            "Acc (With Resilience)": round(float(acc_on), 3),
            "AUC (Baseline)": round(float(auc_off), 3),
            "AUC (With Resilience)": round(float(auc_on), 3),
        })
    return rows


if __name__ == "__main__":
    matrix = run_robustness_matrix(n_per_class=20)
    print("\n=== Robustness Stress-Test Matrix ===")
    for r in matrix:
        print(
            f"{r['Perturbation']:<32} | Acc: {r['Acc (Baseline)']:.3f} -> {r['Acc (With Resilience)']:.3f} "
            f"| AUC: {r['AUC (Baseline)']:.3f} -> {r['AUC (With Resilience)']:.3f}"
        )
