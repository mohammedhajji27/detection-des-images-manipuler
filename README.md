# Détection et localisation de manipulations d’images

Ce projet expérimente la segmentation de zones potentiellement manipulées dans des images. Le notebook principal entraîne et évalue deux modèles : **U-Net avec encodeur ResNet34** et **DeepLabV3+ avec encodeur ResNet34**.

> Les cartes prédites indiquent des zones à examiner. Elles ne constituent pas, à elles seules, une preuve qu’une image a été manipulée.

## Contenu du dépôt

```text
projet-detection-images/
├── data/                 # données locales, non suivies par Git
├── models/               # poids entraînés, non suivis par Git
├── notebooks/
│   └── projet_deep_L.ipynb
├── reports/              # rapport PDF final
├── schemas_modeles/      # schémas des architectures et des couches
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

Installe les bibliothèques nécessaires au notebook :

```bash
python -m pip install --upgrade pip
python -m pip install jupyter ipykernel torch torchvision segmentation-models-pytorch opencv-python numpy pandas matplotlib albumentations scikit-learn tqdm
```

Pour installer PyTorch avec CUDA, utilise la commande correspondant à ta configuration sur le site officiel de PyTorch.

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
