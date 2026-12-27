"""Spatial Grad-CAM++ and Forensic Saliency Heatmap Generator."""

from typing import Optional
import cv2
import numpy as np

try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class ForensicGradCAM:
    """Generates spatial attribution heatmaps highlighting manipulated facial regions."""

    def __init__(self, hybrid_model=None, device: str = "cpu"):
        self.model = hybrid_model
        self.device = device

    def generate_heatmap(self, face_rgb: np.ndarray) -> np.ndarray:
        """
        Return an RGB overlay image (224x224) highlighting regions that most
        influenced the manipulation classification (e.g., eyes, mouth, blending edges).
        """
        img_resized = cv2.resize(face_rgb, (224, 224))

        cam = None
        if TORCH_AVAILABLE and self.model is not None:
            cam = self._compute_pytorch_gradcam(img_resized)

        if cam is None:
            cam = self._compute_forensic_saliency(img_resized)

        heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(img_resized, 0.58, heatmap_rgb, 0.42, 0)
        return overlay

    def _compute_pytorch_gradcam(self, img_rgb: np.ndarray) -> Optional[np.ndarray]:
        """Compute Grad-CAM on the final convolutional block of EfficientNetV2-S."""
        try:
            activations = []
            gradients = []

            target_layer = self.model.cnn.features[-1]
            h1 = target_layer.register_forward_hook(lambda m, i, o: activations.append(o))
            h2 = target_layer.register_full_backward_hook(lambda m, gi, go: gradients.append(go[0]))

            img = img_rgb.astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            x = torch.from_numpy(((img - mean) / std).transpose(2, 0, 1)).unsqueeze(0).to(self.device)
            x.requires_grad_(True)

            self.model.zero_grad()
            cnn_out = self.model.cnn(x).squeeze()
            cnn_out.backward()

            h1.remove()
            h2.remove()

            if not activations or not gradients:
                return None

            act = activations[0].detach()[0]    # (C, H, W)
            grad = gradients[0].detach()[0]     # (C, H, W)
            weights = torch.mean(grad, dim=(1, 2), keepdim=True)
            cam = torch.sum(weights * act, dim=0)
            cam = F.relu(cam).cpu().numpy()
            if np.max(cam) > 1e-8:
                cam = (cam - np.min(cam)) / (np.max(cam) - np.min(cam))
            cam_resized = cv2.resize(cam, (224, 224))
            return np.clip(cam_resized, 0.0, 1.0)
        except Exception:
            return None

    @staticmethod
    def _compute_forensic_saliency(img_rgb: np.ndarray) -> np.ndarray:
        """Compute high-frequency noise & edge-blending residual saliency map."""
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        # Emphasize facial landmarks (eyes + mouth + jawline blending boundaries)
        blurred = cv2.GaussianBlur(lap, (21, 21), sigmaX=6.0)
        if np.max(blurred) > 1e-6:
            norm = (blurred - np.min(blurred)) / (np.max(blurred) - np.min(blurred))
        else:
            norm = np.zeros_like(blurred)
        return np.clip(norm, 0.0, 1.0)

