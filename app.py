"""Application web Streamlit pour comparer U-Net (ResNet34 + SCSE) et DeepLabV3+ (ResNet34)."""

from __future__ import annotations

import io

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from inference import (
    MODELS_DIR,
    MODEL_SPECS,
    create_overlay,
    get_device,
    load_model,
    mask_to_uint8,
    predict_mask,
    preprocess_image,
)

st.set_page_config(
    page_title="Détection de manipulations d'images",
    layout="wide",
)


@st.cache_resource(show_spinner="Chargement du modèle...")
def _load_cached_model(model_key: str, device_str: str, mtime_ns: int):
    """Charge et met en cache un modèle (invalidé si le fichier change)."""
    import torch

    model, error = load_model(model_key, torch.device(device_str))
    if model is None:
        raise RuntimeError(error or "Erreur de chargement inconnue.")
    return model


def get_cached_model(model_key: str, device_str: str):
    """Retourne (model, None) ou (None, erreur) sans mettre en cache les échecs."""
    spec = MODEL_SPECS[model_key]
    weight_path = MODELS_DIR / spec.filename
    if not weight_path.is_file():
        return (
            None,
            f"Fichier de poids introuvable pour **{spec.label}** : "
            f"`models/{spec.filename}`. Placez ce fichier dans le dossier `models/`.",
        )
    try:
        mtime_ns = weight_path.stat().st_mtime_ns
        return _load_cached_model(model_key, device_str, mtime_ns), None
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)


def read_uploaded_image(uploaded_file) -> np.ndarray:
    """Lit l'image téléversée en mémoire et la convertit en tableau RGB uint8."""
    raw_bytes = uploaded_file.getvalue()
    with Image.open(io.BytesIO(raw_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        img_rgb = img.convert("RGB")
        return np.array(img_rgb, dtype=np.uint8)


def main() -> None:
    st.title("Détection et localisation de manipulations d'images")
    st.write(
        "Comparez les cartes d'alerte produites par **U-Net (ResNet34 + attention SCSE)** "
        "et **DeepLabV3+ (ResNet34)** sur une image téléversée."
    )

    st.info(
        "Les zones affichées sont des alertes du modèle et ne prouvent pas à elles seules "
        "une manipulation. Les résultats peuvent varier selon l’image."
    )

    device = get_device()

    with st.sidebar:
        st.header("Paramètres d'analyse")

        model_choice = st.radio(
            "Modèles à exécuter",
            options=[
                "Les deux modèles",
                MODEL_SPECS["unet"].label,
                MODEL_SPECS["deeplabv3plus"].label,
            ],
            index=0,
        )

        threshold = st.slider(
            "Seuil de décision (score par pixel)",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.05,
            help="Un pixel est signalé si son score après sigmoïde est supérieur ou égal à ce seuil.",
        )

        st.divider()
        st.subheader("État des modèles")
        st.caption(f"Périphérique d'inférence : `{device.type.upper()}`")

        selected_keys = (
            ["unet", "deeplabv3plus"]
            if model_choice == "Les deux modèles"
            else [
                key
                for key, spec in MODEL_SPECS.items()
                if spec.label == model_choice
            ]
        )

        loaded_models = {}
        load_errors = {}
        for key in selected_keys:
            model, error = get_cached_model(key, str(device))
            if model is not None:
                loaded_models[key] = model
                st.success(f"{MODEL_SPECS[key].label} prêt")
            else:
                load_errors[key] = error
                st.warning(f"{MODEL_SPECS[key].label} indisponible")

        if load_errors:
            st.caption(
                "Placez les fichiers `best_unet_resnet34.pth` et "
                "`best_deeplabv3plus_resnet34.pth` dans le dossier `models/`."
            )

        st.divider()
        st.caption(
            "Confidentialité : les images téléversées sont traitées uniquement en mémoire "
            "et ne sont pas conservées par l'application."
        )

    uploaded_file = st.file_uploader(
        "Téléversez une image (JPG, JPEG ou PNG)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is None:
        st.caption("Sélectionnez une image ci-dessus puis cliquez sur **Lancer l'analyse**.")
        return

    try:
        image_rgb = read_uploaded_image(uploaded_file)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Impossible de lire cette image ({type(exc).__name__}: {exc}).")
        return

    st.caption(
        f"Image chargée en mémoire : `{uploaded_file.name}` "
        f"({image_rgb.shape[1]} × {image_rgb.shape[0]} px). Aucune sauvegarde sur disque."
    )

    run_clicked = st.button("Lancer l'analyse", type="primary")

    if not run_clicked:
        st.image(image_rgb, caption="Aperçu de l'image originale", width=384)
        return

    for key, err_msg in load_errors.items():
        st.error(err_msg)

    if not loaded_models:
        st.error(
            "Aucun des modèles sélectionnés n'a pu être chargé. "
            "Vérifiez la présence des fichiers `.pth` dans le dossier `models/`."
        )
        return

    with st.spinner("Analyse en cours..."):
        prep = preprocess_image(image_rgb)
        results = {
            key: predict_mask(model, prep, device, threshold)
            for key, model in loaded_models.items()
        }

    columns = st.columns(1 + len(results))

    with columns[0]:
        st.subheader("Image originale")
        st.image(image_rgb, use_container_width=True)

    for col, (key, res) in zip(columns[1:], results.items()):
        spec = MODEL_SPECS[key]
        with col:
            st.subheader(spec.label)
            st.metric(
                label="Proportion de pixels signalés par le modèle",
                value=f"{res['flagged_pct']:.2f} %",
            )
            overlay_rgb = create_overlay(image_rgb, res["mask"])
            mask_img = mask_to_uint8(res["mask"])

            st.image(
                overlay_rgb,
                caption="Superposition rouge des zones signalées",
                use_container_width=True,
            )
            st.image(
                mask_img,
                caption=f"Masque binaire (seuil {threshold:.2f})",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
