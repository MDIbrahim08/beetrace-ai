"""Trains Dual-Architecture HybridForensicNet (EfficientNetV2-S + ViT-B/16)
on real-world face deepfake imagery (Sowaiba01/Deepfake from HuggingFace)
plus synthetic calibration samples, saving models/forensic_hybrid.pth.
"""

from concurrent.futures import ThreadPoolExecutor
import os
import sys
from typing import List, Tuple

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
from huggingface_hub import HfApi, hf_hub_download
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.utils.sample_generator import _draw_synthetic_face
from src.vision.face_extractor import FaceExtractor
from src.vision.visual_detector import HybridForensicNet, VisualDeepfakeDetector

REPO_ID = "Sowaiba01/Deepfake"
REAL_WORLD_DIR = os.path.join(PROJECT_ROOT, "data", "real_world")


def download_real_world_subset(n_per_class: int = 150) -> Tuple[List[str], List[str]]:
    """Download a balanced real-world Real vs Fake face dataset from HuggingFace."""
    real_dir = os.path.join(REAL_WORLD_DIR, "real")
    fake_dir = os.path.join(REAL_WORLD_DIR, "fake")
    os.makedirs(real_dir, exist_ok=True)
    os.makedirs(fake_dir, exist_ok=True)

    existing_real = sorted(
        os.path.join(real_dir, f) for f in os.listdir(real_dir) if f.lower().endswith((".jpg", ".png"))
    )
    existing_fake = sorted(
        os.path.join(fake_dir, f) for f in os.listdir(fake_dir) if f.lower().endswith((".jpg", ".png"))
    )
    if len(existing_real) >= n_per_class and len(existing_fake) >= n_per_class:
        return existing_real[:n_per_class], existing_fake[:n_per_class]

    print(f"Fetching real-world dataset index from HuggingFace ({REPO_ID})...")
    api = HfApi()
    all_files = api.list_repo_files(REPO_ID, repo_type="dataset")
    real_files = sorted(f for f in all_files if f.startswith("real/") and f.lower().endswith((".jpg", ".png")))[:n_per_class]
    fake_files = sorted(f for f in all_files if f.startswith("fake/") and f.lower().endswith((".jpg", ".png")))[:n_per_class]

    def _fetch(repo_file: str, out_dir: str) -> str:
        dst = os.path.join(out_dir, os.path.basename(repo_file))
        if not os.path.exists(dst):
            cached = hf_hub_download(repo_id=REPO_ID, filename=repo_file, repo_type="dataset")
            with open(cached, "rb") as src_f, open(dst, "wb") as dst_f:
                dst_f.write(src_f.read())
        return dst

    print(f"Downloading {len(real_files)} real + {len(fake_files)} deepfake faces...")
    with ThreadPoolExecutor(max_workers=8) as pool:
        real_paths = list(pool.map(lambda f: _fetch(f, real_dir), real_files))
        fake_paths = list(pool.map(lambda f: _fetch(f, fake_dir), fake_files))

    return real_paths, fake_paths


def build_datasets(n_per_class: int = 150, seed: int = 42):
    """Load real-world faces via FaceExtractor and split 80/20 train/val."""
    real_paths, fake_paths = download_real_world_subset(n_per_class=n_per_class)
    face_ext = FaceExtractor()

    def _load_images(paths: List[str], label: float):
        tensors = []
        for p in paths:
            bgr = cv2.imread(p)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            crop = face_ext.extract_from_image(rgb).face_crop
            tensors.append(VisualDeepfakeDetector._preprocess_tensor(crop).squeeze(0))
        return tensors, [label] * len(tensors)

    real_x, real_y = _load_images(real_paths, 0.0)
    fake_x, fake_y = _load_images(fake_paths, 1.0)

    split_r = int(0.8 * len(real_x))
    split_f = int(0.8 * len(fake_x))

    x_train_list = real_x[:split_r] + fake_x[:split_f]
    y_train_list = real_y[:split_r] + fake_y[:split_f]
    x_val_list = real_x[split_r:] + fake_x[split_f:]
    y_val_list = real_y[split_r:] + fake_y[split_f:]

    # Include small synthetic calibration set so demo samples remain aligned
    rng = np.random.default_rng(seed)
    for label in (0, 1):
        for _ in range(15):
            bgr = _draw_synthetic_face(size=224, is_deepfake=bool(label == 1), rng=rng)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            x_train_list.append(VisualDeepfakeDetector._preprocess_tensor(rgb).squeeze(0))
            y_train_list.append(float(label))

    return (
        torch.stack(x_train_list),
        torch.tensor(y_train_list, dtype=torch.float32),
        torch.stack(x_val_list),
        torch.tensor(y_val_list, dtype=torch.float32),
    )


def train_and_save():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Preparing real-world training & validation sets on {device}...", flush=True)
    x_train, y_train, x_val, y_val = build_datasets(n_per_class=250)
    print(f"Dataset ready -> Train: {len(x_train)} images | Held-out Real-World Val: {len(x_val)} images", flush=True)

    # Transfer learning with ImageNet pretrained EfficientNetV2-S + ViT-B/16
    model = HybridForensicNet(pretrained=True).to(device)
    model.eval()

    # Extract frozen backbone embeddings in a single pass for fast, exact head training
    def _extract_features(x_tensor: torch.Tensor):
        cnn_feats, vit_feats = [], []
        loader = DataLoader(TensorDataset(x_tensor), batch_size=32, shuffle=False)
        with torch.no_grad():
            for (bx,) in loader:
                bx = bx.to(device)
                # EfficientNetV2-S pooled features (1280-d)
                cf = model.cnn.avgpool(model.cnn.features(bx)).flatten(1)
                # ViT-B/16 CLS token features (768-d)
                vx = model.vit._process_input(bx)
                n = vx.shape[0]
                batch_cls = model.vit.class_token.expand(n, -1, -1)
                vx = torch.cat([batch_cls, vx], dim=1)
                vx = model.vit.encoder(vx)
                vf = vx[:, 0]
                cnn_feats.append(cf.cpu())
                vit_feats.append(vf.cpu())
        return torch.cat(cnn_feats, dim=0), torch.cat(vit_feats, dim=0)

    print("Extracting EfficientNetV2-S + ViT-B/16 embeddings...", flush=True)
    c_tr, v_tr = _extract_features(x_train)
    c_va, v_va = _extract_features(x_val)

    head_params = list(model.cnn.classifier.parameters()) + list(model.vit.heads.head.parameters())
    optimizer = torch.optim.AdamW(head_params, lr=2e-3, weight_decay=1e-4)
    criterion = nn.BCELoss()

    epochs = 40
    for epoch in range(1, epochs + 1):
        model.cnn.classifier.train()
        model.vit.heads.head.train()
        optimizer.zero_grad()
        p_cnn = torch.sigmoid(model.cnn.classifier(c_tr.to(device))).squeeze(-1)
        p_vit = torch.sigmoid(model.vit.heads.head(v_tr.to(device))).squeeze(-1)
        loss = 0.5 * criterion(p_cnn, y_train.to(device)) + 0.5 * criterion(p_vit, y_train.to(device))
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch}/{epochs} | Train Loss: {float(loss.item()):.4f}", flush=True)

    model.eval()
    with torch.no_grad():
        p_cnn = torch.sigmoid(model.cnn.classifier(c_va.to(device))).squeeze(-1)
        p_vit = torch.sigmoid(model.vit.heads.head(v_va.to(device))).squeeze(-1)
        ens = (0.55 * p_cnn + 0.45 * p_vit).cpu().numpy()
    y_true = y_val.numpy()
    acc = accuracy_score(y_true, (ens >= 0.5).astype(int))
    auc = roc_auc_score(y_true, ens)
    print(f"Real-World Validation Accuracy: {acc*100:.2f}% | ROC-AUC: {auc:.4f}", flush=True)

    models_dir = os.path.join(PROJECT_ROOT, "models")
    os.makedirs(models_dir, exist_ok=True)
    ckpt_path = os.path.join(models_dir, "forensic_hybrid.pth")
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved trained checkpoint to: {ckpt_path}", flush=True)


if __name__ == "__main__":
    train_and_save()
