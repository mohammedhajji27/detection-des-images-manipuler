"""Utilitaires de chargement des modèles, prétraitement et inférence.

Reproduit fidèlement les architectures et le prétraitement du notebook
``notebooks/projet_deep_L.ipynb`` pour l'application Streamlit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

IMAGE_SIZE = 384
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

MODELS_DIR = Path(__file__).resolve().parent / "models"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    filename: str
    builder: Callable[[], nn.Module]


def get_device() -> torch.device:
    """Retourne CUDA si disponible, sinon CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_unet() -> nn.Module:
    """Reconstruit U-Net (ResNet34 + attention SCSE + Dropout2d) comme dans le notebook."""
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1,
        decoder_attention_type="scse",
    )
    model.segmentation_head = nn.Sequential(
        nn.Dropout2d(p=0.2),
        model.segmentation_head,
    )
    return model


def build_deeplabv3plus() -> nn.Module:
    """Reconstruit DeepLabV3+ (ResNet34) comme dans le notebook."""
    return smp.DeepLabV3Plus(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )


MODEL_SPECS: dict[str, ModelSpec] = {
    "unet": ModelSpec(
        key="unet",
        label="U-Net CASIA2 (ResNet34 + SCSE)",
        filename="best_unet_resnet34.pth",
        builder=build_unet,
    ),
    "deeplabv3plus": ModelSpec(
        key="deeplabv3plus",
        label="DeepLabV3+ CASIA2 (ResNet34)",
        filename="best_deeplabv3plus_resnet34.pth",
        builder=build_deeplabv3plus,
    ),
    "unet_deal300k": ModelSpec(
        key="unet_deal300k",
        label="U-Net DEAL-300K (ResNet34 + SCSE)",
        filename="best_unet_resnet34_deal300k.pth",
        builder=build_unet,
    ),
}


def load_model(model_key: str, device: torch.device) -> tuple[nn.Module | None, str | None]:
    """Charge un modèle et ses poids de façon sécurisée.

    Retourne ``(model, None)`` en cas de succès, ou ``(None, message_erreur)``
    si le fichier est absent, illisible ou incompatible avec l'architecture.
    """
    spec = MODEL_SPECS[model_key]
    weight_path = MODELS_DIR / spec.filename

    if not weight_path.is_file():
        return (
            None,
            f"Fichier de poids introuvable pour **{spec.label}** : "
            f"`models/{spec.filename}`. Placez ce fichier dans le dossier `models/`.",
        )

    try:
        model = spec.builder()
        state_dict = torch.load(weight_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        model = model.to(device).eval()
        return model, None
    except Exception as exc:  # noqa: BLE001 - remonte un message clair à l'UI
        return (
            None,
            f"Impossible de charger les poids de **{spec.label}** (`models/{spec.filename}`). "
            f"Le fichier est peut-être corrompu ou ne correspond pas à l'architecture attendue "
            f"({type(exc).__name__}: {exc}).",
        )


def preprocess_image(image_rgb: np.ndarray) -> dict:
    """Redimensionne en conservant les proportions, ajoute du padding 384x384 et normalise."""
    h, w = image_rgb.shape[:2]
    scale = min(IMAGE_SIZE / w, IMAGE_SIZE / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    x = (IMAGE_SIZE - new_w) // 2
    y = (IMAGE_SIZE - new_h) // 2
    canvas[y : y + new_h, x : x + new_w] = resized

    normalized = (canvas.astype(np.float32) / 255.0 - MEAN) / STD
    tensor = torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0)

    return {
        "tensor": tensor,
        "orig_size": (w, h),
        "crop_box": (x, y, new_w, new_h),
    }


@torch.no_grad()
def predict_mask(
    model: nn.Module,
    prep: dict,
    device: torch.device,
    threshold: float,
) -> dict:
    """Exécute l'inférence, retire le padding et remet le masque à la taille originale."""
    model.eval()
    logits = model(prep["tensor"].to(device))
    probs_384 = torch.sigmoid(logits.float())[0, 0].cpu().numpy()

    x, y, new_w, new_h = prep["crop_box"]
    probs_unpadded = probs_384[y : y + new_h, x : x + new_w]

    w, h = prep["orig_size"]
    probs_orig = cv2.resize(probs_unpadded, (w, h), interpolation=cv2.INTER_LINEAR)

    mask_bool = probs_orig >= threshold
    flagged_pct = float(mask_bool.mean()) * 100.0

    return {
        "probs": probs_orig,
        "mask": mask_bool,
        "flagged_pct": flagged_pct,
    }


def create_overlay(
    image_rgb: np.ndarray,
    mask_bool: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Superpose en rouge les zones signalées sur l'image RGB originale."""
    overlay = image_rgb.astype(np.float32) / 255.0
    red = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    overlay[mask_bool] = (1.0 - alpha) * overlay[mask_bool] + alpha * red
    return (np.clip(overlay, 0.0, 1.0) * 255.0).astype(np.uint8)


def mask_to_uint8(mask_bool: np.ndarray) -> np.ndarray:
    """Convertit un masque booléen en image niveaux de gris 0/255 pour affichage."""
    return mask_bool.astype(np.uint8) * 255
