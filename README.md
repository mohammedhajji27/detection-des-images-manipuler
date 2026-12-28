# Détection et localisation de manipulations d’images

Ce projet expérimente la segmentation de zones potentiellement manipulées dans des images. Le notebook principal entraîne et évalue deux modèles : **U-Net avec encodeur ResNet34** et **DeepLabV3+ avec encodeur ResNet34**.

> Les cartes prédites indiquent des zones à examiner. Elles ne constituent pas, à elles seules, une preuve qu’une image a été manipulée.

## Contenu du dépôt

```text
projet-detection-images/
├── app.py                # application web Streamlit
├── inference.py          # chargement des modèles, prétraitement et inférence
├── data/                 # données locales, non suivies par Git
├── models/               # poids entraînés, non suivis par Git
├── notebooks/
│   └── projet_deep_L.ipynb
├── reports/              # rapport PDF final
├── schemas_modeles/      # schémas des architectures et des couches
├── requirements.txt
└── README.md
```

Les données CASIA2 et les poids entraînés ne sont pas inclus dans ce dépôt. Ils sont volumineux et doivent être obtenus ou placés localement avant l’exécution.

## Modèles

Le notebook utilise ces fichiers de poids :

- `models/best_unet_resnet34.pth`
- `models/best_deeplabv3plus_resnet34.pth`

Les poids ne sont pas versionnés dans Git. Si tu les distribues séparément, indique ici un lien de téléchargement autorisé et vérifie que chaque fichier fait moins de 100 Mo pour un dépôt GitHub standard.

## Préparer l’environnement

Python 3.10 ou plus récent est recommandé. Depuis le dossier du projet :

```bash
python -m venv .venv
```

Active ensuite l’environnement :

```powershell
.venv\Scripts\Activate.ps1
```

```bash
source .venv/bin/activate
```

Installe les bibliothèques nécessaires (notebook et application web) :

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Pour installer PyTorch avec CUDA, utilise la commande correspondant à ta configuration sur le site officiel de PyTorch.

## Lancer l’application web (Streamlit)

Assure-toi d’avoir placé les poids entraînés dans le dossier `models/` :

- `models/best_unet_resnet34.pth`
- `models/best_deeplabv3plus_resnet34.pth`

Puis lance l’interface interactive depuis le dossier du projet :

```bash
streamlit run app.py
```

L’application permet de téléverser une image (JPG, JPEG ou PNG), de choisir U-Net, DeepLabV3+ ou les deux, de régler le seuil de détection et de visualiser les masques et superpositions rouges. Les images téléversées sont traitées uniquement en mémoire et ne sont ni enregistrées sur le serveur ni conservées après l’analyse.

## Préparer les fichiers

Place le jeu de données préparé dans un dossier `CASIA2_PROCESSED` avec cette structure :

```text
CASIA2_PROCESSED/
├── dataset_split/
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
└── models/
    ├── best_unet_resnet34.pth
    └── best_deeplabv3plus_resnet34.pth
```

Les CSV doivent contenir les colonnes attendues par le notebook (`image_path`, `mask_path` et, pour les cellules de classification, `original_image_path`). Les chemins des images et masques référencés dans les CSV doivent être valides sur ta machine.

Dans le notebook, adapte les variables `BASE_DIR` et `DATASET_DIR` aux chemins locaux. Elles sont définies dans les cellules de configuration des modèles. Ne conserve pas un chemin absolu vers le PC d’un autre utilisateur.

## Lancer le notebook

Depuis le dossier du projet :

```bash
python -m jupyter lab
```

Ouvre `notebooks/projet_deep_L.ipynb`, sélectionne l’environnement Python créé plus haut, puis exécute les cellules dans l’ordre. L’entraînement peut prendre du temps et bénéficier d’un GPU. Pour seulement tester des modèles déjà entraînés, vérifie que leurs fichiers `.pth` sont disponibles aux chemins configurés dans le notebook.

## Schémas

- [Vue générale U-Net ResNet34](schemas_modeles/structure_unet_resnet34.svg)
- [Couches U-Net ResNet34](schemas_modeles/couches_unet_resnet34.svg)
- [Vue générale DeepLabV3+ ResNet34](schemas_modeles/structure_deeplabv3plus_resnet34.svg)
- [Couches DeepLabV3+ ResNet34](schemas_modeles/couches_deeplabv3plus_resnet34.svg)

## Résultats et rapport

Le dossier `reports/` est réservé au rapport final et aux éventuelles figures exportées. Les métriques publiées doivent provenir des évaluations effectuées dans le notebook. Les performances sur deux photos personnelles ne remplacent pas une évaluation sur un jeu de test annoté.

## Confidentialité

N’ajoute pas de photos personnelles, de données privées ou de clés d’accès au dépôt public. Si une application web est ajoutée, indique clairement si les images téléversées sont conservées ou supprimées après l’analyse.
