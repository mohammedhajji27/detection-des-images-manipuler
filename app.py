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
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Améliore la lisibilité et la présentation tout en restant compatible thème clair/sombre."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }
        .hero-box {
            padding: 1.25rem 1.5rem;
            border-radius: 0.75rem;
            border: 1px solid rgba(128, 128, 128, 0.25);
            background: rgba(128, 128, 128, 0.06);
            margin-bottom: 1rem;
        }
        .hero-box h1 {
            margin: 0 0 0.4rem 0;
            font-size: 1.85rem;
        }
        .hero-box p {
            margin: 0;
            opacity: 0.9;
        }
        </style>
        """,
        unsafe_allow_html=True,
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
    inject_custom_css()

    st.markdown(
        """
        <div class="hero-box">
            <h1>Détection et localisation de manipulations d'images</h1>
            <p>
                Comparez les zones signalées par <strong>U-Net CASIA2 (ResNet34 + SCSE)</strong>,
                <strong>DeepLabV3+ CASIA2 (ResNet34)</strong> et
                <strong>U-Net DEAL-300K (ResNet34 + SCSE)</strong> sur une image téléversée.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_warn, col_scope = st.columns(2)
    with col_warn:
        st.info(
            "**Avertissement :** Les zones affichées sont des alertes du modèle et ne prouvent "
            "pas à elles seules une manipulation. Les résultats peuvent varier selon l’image."
        )
    with col_scope:
        st.warning(
            "**Périmètre des modèles :** Les modèles **CASIA2** ciblent les montages locaux "
            "(insertion d’un élément ou d’un sticker, copier-coller d’une zone) ; le modèle **DEAL-300K** "
            "cible les retouches par IA / diffusion (seuil optimal calibré sur validation : `0.30`). "
            "Ils ne sont **pas** conçus pour détecter des retouches globales (filtre, luminosité/contraste, compression)."
        )

    device = get_device()

    with st.sidebar:
        st.header("Paramètres d'analyse")

        all_labels = [spec.label for spec in MODEL_SPECS.values()]
        selected_labels = st.multiselect(
            "Modèles à exécuter",
            options=all_labels,
            default=all_labels,
        )
        model_choice = ", ".join(selected_labels) if selected_labels else "Aucun"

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

        selected_keys = [
            key for key, spec in MODEL_SPECS.items() if spec.label in selected_labels
        ]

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
                "Placez les fichiers `.pth` attendus (`best_unet_resnet34.pth`, "
                "`best_deeplabv3plus_resnet34.pth`, `best_unet_resnet34_deal300k.pth`) "
                "dans le dossier `models/`."
            )

        st.divider()
        st.caption(
            "Confidentialité : les images téléversées sont traitées uniquement en mémoire "
            "et ne sont pas conservées par l'application."
        )

    with st.container(border=True):
        uploaded_file = st.file_uploader(
            "Téléversez une image (JPG, JPEG ou PNG)",
            type=["jpg", "jpeg", "png"],
        )

        if uploaded_file is None:
            st.caption(
                "Sélectionnez une image ci-dessus (par exemple une image contenant un ajout ou montage local), "
                "puis cliquez sur **Lancer l'analyse**."
            )
            return

        try:
            image_rgb = read_uploaded_image(uploaded_file)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Impossible de lire cette image ({type(exc).__name__}: {exc}).")
            return

        info_col, btn_col = st.columns([3, 1], vertical_alignment="center")
        with info_col:
            st.caption(
                f"Image chargée en mémoire : `{uploaded_file.name}` "
                f"({image_rgb.shape[1]} × {image_rgb.shape[0]} px). "
                "Aucune sauvegarde sur le serveur."
            )
        with btn_col:
            run_clicked = st.button("Lancer l'analyse", type="primary", use_container_width=True)

    if not run_clicked:
        preview_col, summary_col = st.columns([1, 1])
        with preview_col:
            with st.container(border=True):
                st.subheader("Aperçu de l'image")
                st.image(image_rgb, use_container_width=True)
        with summary_col:
            with st.container(border=True):
                st.subheader("Configuration sélectionnée")
                st.markdown(f"- **Modèle(s)** : {model_choice}")
                st.markdown(f"- **Seuil de décision** : `{threshold:.2f}`")
                st.markdown("- **Prétraitement** : redimensionnement avec padding vers `384 × 384`, puis remise à la taille d'origine")
                st.caption("Cliquez sur **Lancer l'analyse** pour afficher les masques et superpositions.")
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

    st.subheader("Résultats de l'analyse")
    columns = st.columns(1 + len(results))

    with columns[0]:
        with st.container(border=True):
            st.markdown("#### Image originale")
            st.caption(f"Dimensions : {image_rgb.shape[1]} × {image_rgb.shape[0]} px")
            st.image(image_rgb, use_container_width=True)

    for col, (key, res) in zip(columns[1:], results.items()):
        spec = MODEL_SPECS[key]
        with col:
            with st.container(border=True):
                st.markdown(f"#### {spec.label}")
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
