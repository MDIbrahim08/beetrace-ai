"""Labeled Dataset Benchmark Runner (Accuracy, Precision, Recall, F1, ROC-AUC, EER)."""

from typing import Dict, List, Tuple
import cv2
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.utils.sample_generator import _draw_synthetic_face
from src.vision.frequency_analyzer import FrequencyAnalyzer
from src.vision.visual_detector import VisualDeepfakeDetector


def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Compute Equal Error Rate (EER) where FPR == FNR."""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) * 0.5)


def evaluate_models(n_per_class: int = 30) -> Dict[str, dict]:
    """
    Evaluate CNN, ViT, Frequency-FFT, and Multimodal Ensemble on a balanced
    labeled test set (n_per_class authentic + n_per_class manipulated samples).
    """
    rng = np.random.default_rng(101)
    detector = VisualDeepfakeDetector(use_pretrained=False)
    freq_analyzer = FrequencyAnalyzer()

    y_true: List[int] = []
    cnn_probs: List[float] = []
    vit_probs: List[float] = []
    fft_probs: List[float] = []
    ens_probs: List[float] = []

    for label in (0, 1):
        is_fake = bool(label == 1)
        for _ in range(n_per_class):
            bgr = _draw_synthetic_face(
                pulse_offset=float(rng.uniform(-1.0, 1.0)),
                mouth_open=float(rng.uniform(0.1, 0.85)),
                blink=bool(rng.random() < 0.15 and not is_fake),
                is_deepfake=is_fake,
                rng=rng,
            )
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            vis_pred = detector.predict_frames([rgb], apply_resilience=True)
            fft_pred = freq_analyzer.analyze_face(rgb)

            y_true.append(label)
            cnn_probs.append(vis_pred.cnn_fake_prob)
            vit_probs.append(vis_pred.vit_fake_prob)
            fft_probs.append(fft_pred.fake_probability)
            ens_probs.append(0.45 * vis_pred.cnn_fake_prob + 0.30 * vis_pred.vit_fake_prob + 0.25 * fft_pred.fake_probability)

    y_arr = np.asarray(y_true)
    results = {}
    for name, probs in [
        ("EfficientNetV2 (CNN)", cnn_probs),
        ("Vision Transformer (ViT)", vit_probs),
        ("2D-FFT Frequency", fft_probs),
        ("Multimodal Ensemble", ens_probs),
    ]:
        p_arr = np.asarray(probs)
        preds = (p_arr >= 0.50).astype(int)
        cm = confusion_matrix(y_arr, preds).tolist()
        fpr, tpr, _ = roc_curve(y_arr, p_arr)
        results[name] = {
            "accuracy": round(float(accuracy_score(y_arr, preds)), 4),
            "precision": round(float(precision_score(y_arr, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_arr, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_arr, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_arr, p_arr)), 4),
            "eer": round(compute_eer(y_arr, p_arr), 4),
            "confusion_matrix": cm,
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
        }
    return results


if __name__ == "__main__":
    metrics = evaluate_models(n_per_class=25)
    print("\n=== Deepfake Detector Pro: Model Architecture Benchmark ===")
    for arch, m in metrics.items():
        print(
            f"{arch:<26} | Acc: {m['accuracy']:.3f} | Prec: {m['precision']:.3f} "
            f"| Rec: {m['recall']:.3f} | F1: {m['f1']:.3f} | AUC: {m['roc_auc']:.3f} | EER: {m['eer']:.3f}"
        )

