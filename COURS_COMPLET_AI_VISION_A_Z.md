# Cours Complet (Spécial Débutant) : Construire un Projet IA de Vision par Ordinateur de A à Z

> **Niveau requis** : uniquement les **bases de Python** (`variables`, `listes`, `dictionnaires`, `if/else`, `for`, `def`, `import`).
> **Aucun prérequis en IA ou en mathématiques avancées n'est nécessaire** : chaque mot technique est expliqué avec des mots simples, une analogie de la vie réelle et un **exemple chiffré calculé à la main**.
>
> **Fil rouge réel** : ce cours explique littéralement tout ce qui se trouve dans notre projet [`~/Desktop/pedestrian_crosswalk_ai/`](file:///home/zilyass/Desktop/pedestrian_crosswalk_ai) et son dataset [`~/Desktop/crosswalk_dataset/clean_dataset/`](file:///home/zilyass/Desktop/crosswalk_dataset/clean_dataset) (détection de piétons + décision **`3amr` / `OCCUPE`** vs **`khawi` / `VIDE`**).

---

## Sommaire

- [Chapitre 0 — Avant de commencer : Comment un ordinateur « voit » une image](#chapitre-0--avant-de-commencer--comment-un-ordinateur--voit--une-image)
- [Chapitre 1 — Comprendre l'IA & choisir la bonne tâche](#chapitre-1--comprendre-lia--choisir-la-bonne-tâche)
- [Chapitre 2 — Préparer un environnement Python propre (`uv`, `.venv`, PyTorch)](#chapitre-2--préparer-un-environnement-python-propre-uv-venv-pytorch)
- [Chapitre 3 — Collecte, Audit Visuel & Nettoyage des Données (*Data-Centric AI*)](#chapitre-3--collecte-audit-visuel--nettoyage-des-données-data-centric-ai)
- [Chapitre 4 — Annotations & Mathématiques des Bounding Boxes (calculs pas-à-pas)](#chapitre-4--annotations--mathématiques-des-bounding-boxes-calculs-pas-à-pas)
- [Chapitre 5 — Comprendre YOLOv8 & le Transfer Learning sans jargon](#chapitre-5--comprendre-yolov8--le-transfer-learning-sans-jargon)
- [Chapitre 6 — Évaluer son IA honnêtement (calculs à la main + nos vrais scores)](#chapitre-6--évaluer-son-ia-honnêtement-calculs-à-la-main--nos-vrais-scores)
- [Chapitre 7 — Transformer des boîtes en intelligence : Logique `3amr` / `khawi`](#chapitre-7--transformer-des-boîtes-en-intelligence--logique-3amr--khawi)
- [Chapitre 8 — Déployer son IA : CLI, Vidéo/Webcam, API FastAPI & Interface Web](#chapitre-8--déployer-son-ia--cli-vidéowebcam-api-fastapi--interface-web)
- [Chapitre 9 — Mini-TPs guidés, Checklist universelle, Soutenance & Glossaire A→Z](#chapitre-9--mini-tps-guidés-checklist-universelle-soutenance--glossaire-az)

---

## Chapitre 0 — Avant de commencer : Comment un ordinateur « voit » une image

### 0.1 Une image = juste une grille de nombres

Quand **toi**, tu regardes une photo de rue, tu vois un ciel, une route et un piéton.
Quand **Python**, lui, ouvre cette même photo, il ne voit **aucun piéton** : il voit uniquement un **grand tableau de nombres entiers entre `0` et `255`** appelé **image numérique**.

Chaque petit carré coloré de la photo s'appelle un **pixel**. Chaque pixel couleur est formé de **3 nombres** (mélange de lumière Rouge, Vert, Bleu) :
- `0` = lumière éteinte (noir total si les 3 valent `0` : `(0, 0, 0)`).
- `255` = lumière à fond (blanc total si les 3 valent `255` : `(255, 255, 255)`).

Une image de **480 pixels de haut** et **854 pixels de large** (comme celles de notre source `Bristol`) est donc un tableau 3D de dimensions **`(480, 854, 3)`** — soit $480 \times 854 \times 3 = 1\,229\,760$ nombres !

> [!TIP]
> **En Darija** : *L'ordinateur ma kaychofch tsawr b 3ino — kaychof ghir matrice dyal ar9am mn `0` tal `255`. L'AI hiya wa7d l'fonction mathématique kbira kat9ra had l'ar9am w katgollik: "hadi rahi personne!"*

### 0.2 Le système de coordonnées (piège n°1 des débutants !)

En maths au lycée, l'origine `(0, 0)` est en **bas à gauche** et l'axe `y` monte vers le haut.
**En informatique / OpenCV / YOLO, c'est l'INVERSE sur `y` !**

```text
(0, 0) ──────────────────────────► x  (augmente vers la droite)
  │
  │        (x1, y1) ┌───────────┐
  │                 │  piéton   │
  │                 │           │
  │                 └───────────┘ (x2, y2)
  │                       ▲
  ▼                point des pieds = ((x1 + x2)/2, y2)
  y  (DESCEND vers le bas !)
```

- **`(0, 0)`** est tout en **haut à gauche**.
- **`(x1, y1)`** est le coin **haut-gauche** du rectangle qui entoure le piéton.
- **`(x2, y2)`** est le coin **bas-droite** du rectangle.
- Donc **`y2` est PLUS GRAND que `y1`** (parce que les pieds sont plus bas que la tête !).

### 0.3 Le piège OpenCV : RGB vs BGR

La plupart des logiciels (PIL/Pillow, navigateurs web, Matplotlib) rangent les 3 couleurs d'un pixel dans l'ordre **`(Red, Green, Blue)`** (RGB).
**OpenCV (`cv2`)**, une librairie historique créée en 1999, les range à l'envers : **`(Blue, Green, Red)`** (BGR) !

C'est pour ça que dans notre fichier [`src/crosswalk_analyzer.py`](file:///home/zilyass/Desktop/pedestrian_crosswalk_ai/src/crosswalk_analyzer.py), la couleur **rouge** pour `STOP` est écrite :

```python
COLOR_RED = (48, 59, 255)   # En BGR : Bleu=48, Vert=59, Rouge=255 -> ROUGE !
```

Si tu avais écrit `(255, 0, 0)` dans OpenCV, tes boîtes `STOP` seraient sorties… **bleues** !

### 0.4 Les 3 outils Python indispensables en Vision IA

En dehors des bases de Python (`list`, `dict`, `for`, `def`), tu rencontreras partout ces 3 briques :

```python
from pathlib import Path   # 1. Manipuler des chemins de fichiers proprement
import cv2                 # 2. OpenCV : lire, modifier et dessiner sur des images / vidéos
import numpy as np         # 3. NumPy : stocker les images sous forme de tableaux rapides

# pathlib : fonctionne pareil sur Linux, Mac et Windows
chemin = Path("/home/zilyass/Desktop/crosswalk_dataset/clean_dataset/test/images/kt_s0_0003.jpg")
print(chemin.name)   # "kt_s0_0003.jpg"
print(chemin.stem)   # "kt_s0_0003" (sans l'extension !)
print(chemin.suffix) # ".jpg"

# cv2 + numpy : charger l'image en tableau 3D (Hauteur, Largeur, 3)
image = cv2.imread(str(chemin))
print(type(image))   # <class 'numpy.ndarray'>
print(image.shape)   # Exemple : (375, 1242, 3) -> H=375, W=1242, 3 canaux BGR

hauteur, largeur = image.shape[:2]  # On récupère les 2 premiers nombres

# Dessiner un rectangle rouge d'épaisseur 2 pixels entre (100, 50) et (250, 300)
cv2.rectangle(image, (100, 50), (250, 300), (0, 0, 255), 2)

# Sauvegarder le résultat
cv2.imwrite("resultat_test.jpg", image)
```

> [!NOTE]
> Retiens bien l'ordre de `image.shape` dans OpenCV/NumPy : **`(hauteur, largeur, canaux)`**, alors que **PIL (`Image.open().size`)** renvoie l'ordre inverse **`(largeur, hauteur)`** ! C'est une autre source classique de bugs quand on mélange les deux.

---

## Chapitre 1 — Comprendre l'IA & choisir la bonne tâche

### 1.1 Comment une IA « apprend » (sans aucune formule compliquée)

Imagine que tu apprends à un ami à lancer un ballon dans un panier de basket **les yeux bandés** :
1. **Prédiction (*Forward pass*)** : il lance le ballon un peu au hasard.
2. **Mesure de l'erreur (*Loss*)** : tu lui dis « tu as raté de 2 mètres à gauche ! ».
3. **Correction (*Backpropagation*)** : il ajuste légèrement son bras vers la droite.
4. **Répétition (*Training*)** : après des milliers de lancers et de corrections, il marque presque à chaque fois.

L'**apprentissage supervisé** (*Supervised Learning*) fait exactement la même chose :
- On donne à l'IA **l'image** (l'entrée $X$).
- On lui donne aussi **la bonne réponse** préparée par des humains : les rectangles des piétons (la vérité terrain ou *Ground Truth* $Y$).
- L'IA prédit → mesure son erreur (**Loss**) → ajuste ses millions de petits réglages internes (les **poids** / *weights*) → répète des milliers de fois !

### 1.2 Les 3 grandes tâches en Vision par Ordinateur

Avant d'écrire une seule ligne de code, il faut choisir **la bonne tâche** :

| Tâche | Question posée à l'IA | Réponse de l'IA | Exemple concret |
|---|---|---|---|
| **Classification d'image** | « C'est quoi cette image ? » | 1 seul label pour toute l'image | `chat` (97 %) ou `chien` (3 %) |
| **Détection d'objets** *(notre choix)* | « **Où** sont les objets et **combien** y en a-t-il ? » | Liste de boîtes `[x1, y1, x2, y2]` + classe + confiance | 3 piétons trouvés avec leur position exacte |
| **Segmentation d'instance** | « **Quels pixels exacts** appartiennent à chaque objet ? » | Un masque (silhouette pixel par pixel) par objet | Contour précis de chaque personne / voiture |

**Pourquoi on a choisi la Détection d'objets (`YOLO`) pour notre projet ?**
- Une simple classification dit juste « oui/non » pour toute l'image : elle ne peut **ni compter** les piétons, **ni savoir** si le piéton est **sur** le passage piéton ou loin sur le trottoir.
- La segmentation serait 10× plus lourde à annoter et plus lente sur CPU, sans être nécessaire pour savoir si quelqu'un occupe une zone.
- La **détection d'objets** est le compromis parfait : rapide, précise, donne les boîtes exactes et permet notre logique métier **`3amr` / `ATTENTION` / `khawi`**.

### 1.3 Notre pipeline complet de A à Z

```mermaid
flowchart TD
    A["1. Problème métier<br/>(Détecter piétons + 3amr / khawi)"] --> B["2. Collecte de datasets publics<br/>(KITTI, Penn-Fudan, Bristol)"]
    B --> C["3. Audit visuel & nettoyage<br/>(doublons, rotations, OOB, hors-sujet)"]
    C --> D["4. Conversion au format YOLO<br/>(class x_c y_c w h dans 0..1)"]
    D --> E["5. Split sans fuite<br/>(train / val / test / test_hard)"]
    E --> F["6. Entraînement YOLOv8n<br/>(Transfer Learning + freeze=10)"]
    F --> G["7. Évaluation honnête<br/>(mAP@50, Accuracy, F1, FP/FN)"]
    G --> H["8. Logique métier<br/>(foot-point + zone ROI)"]
    H --> I["9. Déploiement<br/>(CLI + API FastAPI + Web UI)"]
    I --> J["10. Amélioration continue<br/>(GPU, Tracking, Météo)"]
```

---

## Chapitre 2 — Préparer un environnement Python propre (`uv`, `.venv`, PyTorch)

### 2.1 Pourquoi créer un environnement virtuel (`.venv`) ?

Imagine que tu es mécanicien :
- Si tu jettes tous les outils de toutes tes voitures dans **un seul gros carton**, tu vas perdre des pièces et mélanger des clés incompatibles.
- Un **environnement virtuel (`.venv`)**, c'est **une boîte à outils dédiée à un seul projet**. Tu peux installer `torch 2.16` dans `pedestrian_crosswalk_ai/.venv` sans jamais casser un autre projet sur ton PC.

### 2.2 Pourquoi `uv` et Python 3.12 ?

- **`uv`** est un gestionnaire d'environnements Python moderne, **10 à 100× plus rapide** que `pip` classique.
- Ton système utilise Python **3.14**, qui est tellement récent que certains paquets IA (comme certaines versions de PyTorch) ne sont pas encore compatibles avec. Nous avons donc utilisé **Python 3.12**, qui est la version stable recommandée pour l'IA.
- **CPU vs GPU** : ce PC n'a pas de carte graphique NVIDIA (`Iris Xe` intégrée). Par défaut, `pip install torch` télécharge ~2 Go de pilotes NVIDIA (**CUDA**) inutiles. En ajoutant `--index-url https://download.pytorch.org/whl/cpu`, on télécharge uniquement la version **CPU-only** (~213 Mo) !

```bash
# 1. Créer le dossier du projet
mkdir -p ~/Desktop/pedestrian_crosswalk_ai/{src/static,models,results}

# 2. Créer un environnement virtuel isolé avec Python 3.12
uv venv --python 3.12 ~/Desktop/pedestrian_crosswalk_ai/.venv

# 3. Installer PyTorch (CPU léger)
uv pip install --python ~/Desktop/pedestrian_crosswalk_ai/.venv/bin/python \
  torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 4. Installer les autres bibliothèques
uv pip install --python ~/Desktop/pedestrian_crosswalk_ai/.venv/bin/python \
  ultralytics opencv-python-headless pillow pyyaml fastapi uvicorn python-multipart
```

### 2.3 À quoi sert chaque package de `requirements.txt` ?

| Package | Rôle en une phrase simple |
|---|---|
| `torch` & `torchvision` | Le moteur mathématique (**PyTorch**) qui fait tourner et entraîne le réseau de neurones. |
| `ultralytics` | La librairie officielle qui fournit **YOLOv8** (`train`, `val`, `predict`) en quelques lignes. |
| `opencv-python-headless` | Lire images/vidéos, dessiner les rectangles, tester si un point est dans un polygone (`headless` = version serveur sans fenêtres GUI inutiles). |
| `pillow` | Ouvrir/vérifier l'intégrité des images (`Image.verify()`) et convertir facilement les formats JPEG/PNG. |
| `pyyaml` | Lire les fichiers de configuration `.yaml` (comme `data.yaml`). |
| `fastapi` | Construire notre serveur Web / API REST moderne. |
| `uvicorn` | Le moteur qui démarre et fait tourner `fastapi` sur `http://127.0.0.1:8000`. |
| `python-multipart` | Permet à FastAPI de recevoir des **fichiers uploadés** (les photos envoyées depuis le navigateur). |

> [!NOTE]
> Un **fichier `.venv`** ne s'envoie **jamais** sur GitHub ni dans une clé USB pour un ami : on partage seulement `requirements.txt` (la liste des ingrédients), et l'autre personne réinstalle tout chez elle.

---

## Chapitre 3 — Collecte, Audit Visuel & Nettoyage des Données (*Data-Centric AI*)

C'est la partie qui a pris le plus de soin dans ce projet — et c'est **normal** ! En entreprise, un Data Scientist passe souvent **60 % à 80 % de son temps** sur les données.

### 3.1 Comprendre les formats de stockage : `.zip` vs `.parquet`

- **`.zip`** : un dossier compressé classique avec des images `.jpg`/`.png` et des `.txt`.
- **`.parquet`** : un format moderne très utilisé sur **Hugging Face** qui range **des centaines ou milliers d'images + leurs annotations dans un seul fichier binaire ultra-rapide**. Pour lire un `.parquet` en Python, on utilise la bibliothèque **`pyarrow`**.

### 3.2 Les 3 sources propres que nous avons gardées

| Dataset | Contenu | Qualité & résolution | Rôle dans notre projet |
|---|---|---|---|
| **KITTI Vision Benchmark** *(4 shards)* | Photos de caméra embarquée en voiture (rues allemandes) | HD **1224×370 à 1242×375**, 100 % droites, très nettes | Cœur routier (`857` images gardées : `557` avec piétons + `300` routes vides + `120` cas difficiles dans `test_hard/`) |
| **Penn-Fudan Database** | Scènes urbaines et vrais passages piétons annotés à la main | **253 à 1017 px**, nettes | Piétons proches et scènes de passage piéton (`170` images, `423` boîtes) |
| **Bristol Pedestrians** | Images extraites d'une vidéo de marche en ville (UK) | **854×480**, nettes | Piétons urbains en mouvement + vrais fonds vides (`871` images après nettoyage, `5,023` boîtes) |

### 3.3 Étude de cas réelle : les 6 bugs que nous avons attrapés & corrigés

Au début du projet, plusieurs datasets semblaient « bons sur le papier ». Voici ce que l'audit a découvert en réalité :

1. **Bug n°1 — Hors-sujet (`CDSet-3434`)** : il contenait bien des passages piétons… mais les rectangles entouraient les **lignes blanches sur le goudron**, pas les **personnes** ! *→ Supprimé.*
2. **Bug n°2 — Mauvaise tâche (`INRIA Person`)** : les images positives étaient des **petits découpages (`96×160`)** centrés sur une personne, sans fichier de coordonnées de boîtes. Parfait pour de la classification, **inutilisable** pour YOLO. *→ Supprimé.*
3. **Bug n°3 — Doublon caché (`Roboflow Pedestrian`)** : c'était exactement **Penn-Fudan redimensionné en `224×224`** ! Mélanger un dataset et sa copie crée un **Data Leakage** (l'IA voit la même image dans `train` et dans `test`, elle triche sans s'en rendre compte). *→ Supprimé.*
4. **Bug n°4 — Fuite temporelle vidéo & frames parasites (`Bristol`)** :
   - Les 900 photos viennent d'une **seule vidéo continue**. Si tu fais un mélange aléatoire (`random.shuffle`), la frame `000100` va dans `train` et la frame `000101` (prise 2 secondes plus tard, presque identique !) va dans `test`. Le modèle **mémorise le décor** au lieu d'apprendre à détecter des piétons !
   - **Solution** : découpage strict en **blocs de temps consécutifs** (`000005–000704` pour `train`, `000705–000789` pour `val`, `000790–000875` pour `test`).
   - En plus, l'inspection visuelle a montré que `000000–000004` étaient l'**intro logo YouTube POPtravel** et `000876–000899` montraient **un port, des cygnes et du ciel bleu** → **29 frames retirées** sans perdre **aucun** piéton (`5,023 / 5,023` boîtes conservées) !
5. **Bug n°5 — Images retournées et minuscules (`Hazy Pedestrian`)** : en ouvrant réellement quelques images, nous avons découvert que **71 % à 78 %** faisaient moins de `256 px` (certaines `58×52 px` !), et beaucoup étaient **tête en bas (180°)** ou **couchées sur le côté (90°)** ! Entraîner YOLO là-dessus détruit ses performances. *→ Supprimé et remplacé par KITTI HD.*
6. **Bug n°6 — Boîte corrompue hors image (OOB)** : une boîte dépassait les bords de l'image dans KITTI. *→ Filtrée automatiquement et tracée dans [`cleaning_report.json`](file:///home/zilyass/Desktop/crosswalk_dataset/clean_dataset/cleaning_report.json).*

> [!WARNING]
> **Leçon d'or (en Darija)** : *Ma tti9ch f smiya dyal dataset f internet ! Dima 7el 10 tal 20 tswira b 3inik (w rsem 3lihom les boxes lkhodrin) 9bel ma t'traini. 10 minutes d'inspection katna9dek mn sa3at d'entraînement khassr.*

### 3.4 Pourquoi inclure des images vides (« négatives ») — et le piège des cyclistes

Si tu ne montres à l'IA **que** des photos avec des piétons, elle prend l'habitude de « crier au loup » sur chaque poteau ou poubelle.
Nous avons donc gardé **484 vraies scènes sans piétons** (`300` routes KITTI + `184` scènes Bristol).

**Piège subtil qu'on a évité** : dans KITTI, **216 images** ne contenaient aucun `Pedestrian`, mais contenaient un **`Cyclist`** (une personne sur un vélo !). Si on avait mis ces images comme « vides », on aurait **puni** l'IA quand elle détecte un humain sur un vélo. On les a donc **exclues** du pool d'images négatives.

### 3.5 Comment bien organiser ses dossiers (`train / val / test / test_hard`)

> [!IMPORTANT]
> On entend parfois des débutants dire : *« Je vais diviser mes données en `clean / dirty / test` »*. **C'est une confusion fréquente !**
> - Les données sales/brutes (`raw/` ou `dirty`) servent **uniquement d'archive avant nettoyage** : on n'entraîne **jamais** le modèle directement dessus.
> - Une fois nettoyées (`clean_dataset/`), on divise les données propres en **3 parties (ou 4 avec `test_hard`)** :

| Dossier | Nb d'images | Rôle (analogie scolaire) | Règle stricte |
|---|---:|---|---|
| `train/` | **1,425** | **Les exercices à la maison** : l'IA s'entraîne et corrige ses erreurs dessus. | Jamais utilisé pour juger la vraie note finale. |
| `val/` | **175** | **Les contrôles continus** : vérifié après chaque époque pour garder le meilleur modèle (`best.pt`). | L'IA ne s'entraîne pas directement dessus. |
| `test/` | **178** | **L'examen final** : images totalement inédites pour mesurer la vraie note. | Utilisé **une seule fois à la fin** pour évaluer honnêtement. |
| `test_hard/` | **120** | **L'examen niveau difficile** : uniquement des piétons KITTI cachés, coupés ou petits (`< 45 px`). | Montre au prof les vraies limites du modèle. |

*(Total : **1,898 images propres**, **6,871 boîtes** de piétons, zéro doublon !)*

---

## Chapitre 4 — Annotations & Mathématiques des Bounding Boxes (calculs pas-à-pas)

### 4.1 Les 3 formats d'annotations

Pour dire à l'IA où se trouve chaque piéton, les fichiers d'annotation utilisent l'un de ces 3 formats :

- **PASCAL VOC / KITTI** (pixels) : `(xmin, ymin, xmax, ymax)` → coin haut-gauche et coin bas-droite.
- **COCO** (pixels) : `[xmin, ymin, largeur, hauteur]` → coin haut-gauche + taille.
- **YOLO** (normalisé entre **`0` et `1`**) : `class_id x_centre y_centre largeur hauteur`.

**Pourquoi YOLO divise tout par la largeur et la hauteur de l'image ?**
Pour qu'un rectangle « au milieu » ait les mêmes coordonnées `(0.5, 0.5)` que l'image fasse `512 px`, `640 px` ou `4K`. Ainsi, YOLO peut redimensionner les images automatiquement pendant l'entraînement **sans toucher aux fichiers `.txt`** !

### 4.2 Calcul fait à la main (exemple complet)

Prenons une image de largeur **$W = 1000\text{ px}$** et hauteur **$H = 500\text{ px}$**.
Un piéton est entouré par la boîte en pixels :
- $x_{\min} = 200$, $y_{\min} = 100$ (haut-gauche, près de la tête)
- $x_{\max} = 400$, $y_{\max} = 400$ (bas-droite, près des pieds)
- Classe : `0` (`pedestrian`)

**Étape A — Trouver la largeur et la hauteur en pixels :**
$$\text{largeur}_{\text{px}} = x_{\max} - x_{\min} = 400 - 200 = 200\text{ px}$$
$$\text{hauteur}_{\text{px}} = y_{\max} - y_{\min} = 400 - 100 = 300\text{ px}$$

**Étape B — Trouver le centre en pixels :**
$$x_{c,\text{px}} = \frac{x_{\min} + x_{\max}}{2} = \frac{200 + 400}{2} = 300\text{ px}$$
$$y_{c,\text{px}} = \frac{y_{\min} + y_{\max}}{2} = \frac{100 + 400}{2} = 250\text{ px}$$

**Étape C — Normaliser entre `0` et `1` (diviser par $W = 1000$ ou $H = 500$) :**
$$x_c = \frac{300}{1000} = 0.30, \qquad y_c = \frac{250}{500} = 0.50$$
$$w = \frac{200}{1000} = 0.20, \qquad h = \frac{300}{500} = 0.60$$

**Ligne exacte écrite dans le fichier `.txt` YOLO :**
```text
0 0.300000 0.500000 0.200000 0.600000
```

**Vérification inverse (YOLO → Pixels, pour dessiner avec OpenCV) :**
$$x_{\min} = \left(x_c - \frac{w}{2}\right)W = (0.30 - 0.10) \times 1000 = 200\text{ px} \quad \checkmark$$
$$y_{\min} = \left(y_c - \frac{h}{2}\right)H = (0.50 - 0.30) \times 500 = 100\text{ px} \quad \checkmark$$
$$x_{\max} = \left(x_c + \frac{w}{2}\right)W = (0.30 + 0.10) \times 1000 = 400\text{ px} \quad \checkmark$$
$$y_{\max} = \left(y_c + \frac{h}{2}\right)H = (0.50 + 0.30) \times 500 = 400\text{ px} \quad \checkmark$$

### 4.3 Code Python commenté ligne par ligne (`xyxy_to_yolo`)

```python
def xyxy_to_yolo(x1, y1, x2, y2, img_w, img_h, class_id=0):
    # 1. Sécurité : si la boîte est totalement hors de l'image ou inversée, on la jette
    if x1 >= img_w or y1 >= img_h or x2 <= 0 or y2 <= 0 or x2 <= x1 or y2 <= y1:
        return None

    # 2. "Clamp" : si un bord dépasse légèrement (ex: x1 = -3 ou x2 = 1245), on le ramène dans [0, taille]
    x1c = max(0.0, min(float(img_w), x1))
    x2c = max(0.0, min(float(img_w), x2))
    y1c = max(0.0, min(float(img_h), y1))
    y2c = max(0.0, min(float(img_h), y2))

    # 3. Calculer largeur/hauteur normalisées et ignorer les boîtes microscopiques
    w_norm = (x2c - x1c) / img_w
    h_norm = (y2c - y1c) / img_h
    if w_norm <= 1e-4 or h_norm <= 1e-4:
        return None

    # 4. Calculer le centre normalisé
    xc_norm = (x1c + x2c) / 2.0 / img_w
    yc_norm = (y1c + y2c) / 2.0 / img_h

    # 5. Retourner la ligne formatée avec 6 décimales
    return f"{class_id} {xc_norm:.6f} {yc_norm:.6f} {w_norm:.6f} {h_norm:.6f}"
```

### 4.4 Le fichier carte d'identité : `data.yaml`

Ultralytics a besoin d'un petit fichier texte qui lui indique **où** se trouvent les dossiers et **combien de classes** existent :

```yaml
path: /home/zilyass/Desktop/crosswalk_dataset/clean_dataset  # Dossier racine
train: train/images   # YOLO cherche automatiquement train/labels en remplaçant "images" par "labels" !
val: val/images
test: test/images

nc: 1                 # Number of Classes (ici 1 seule classe)
names: ['pedestrian'] # La classe 0 s'appelle "pedestrian"
```

> [!TIP]
> **Convention magique de YOLO** : tu n'écris même pas le chemin de `labels/` dans `data.yaml`. YOLO remplace automatiquement le mot `images` par `labels` dans le chemin, et `.jpg`/`.png` par `.txt` ! Un fichier `.txt` **complètement vide** signifie : *« cette image est propre et contient 0 piéton »*.

---

## Chapitre 5 — Comprendre YOLOv8 & le Transfer Learning sans jargon

### 5.1 Ce qui se passe à l'intérieur de YOLOv8

**YOLO** signifie **You Only Look Once** (« tu ne regardes l'image qu'une seule fois »). C'est ce qui le rend ultra-rapide (~**19 ms** par photo sur notre CPU, soit ~50 images par seconde !).

```mermaid
flowchart LR
    I["Image<br/>(512 x 512 x 3)"] --> B["Backbone<br/>(Les yeux)<br/>Repère bords, formes,<br/>textures"]
    B --> N["Neck<br/>(Le zoom)<br/>Mélange grands et<br/>petits détails"]
    N --> H["Head<br/>(Le crayon)<br/>Propose des boîtes<br/>et des scores"]
    H --> NMS["NMS<br/>(Le filtre)<br/>Supprime les boîtes<br/>en double"]
    NMS --> O["Sortie propre<br/>Boîtes finales + scores"]
```

**Analogie très simple :**
- **Backbone** = tes yeux qui repèrent des lignes, des couleurs, des silhouettes.
- **Neck** = une loupe intelligente qui regarde à la fois le piéton **tout proche** et le piéton **tout petit au bout de la rue**.
- **Head** = le crayon qui dessine des rectangles possibles avec une note de confiance (ex: `0.87`, `0.81`, `0.12`).
- **NMS (*Non-Maximum Suppression*)** = un filtre anti-doublons !

### 5.2 Comment fonctionne NMS (en 3 étapes faciles)

Sur un même piéton, le Head propose souvent **3 ou 4 boîtes légèrement décalées** :
- Boîte A : confiance **`0.91`**
- Boîte B : confiance `0.84` (chevauche A à 85 %)
- Boîte C : confiance `0.78` (chevauche A à 79 %)

NMS fait simplement :
1. Garde la boîte avec le plus haut score (**Boîte A, `0.91`**).
2. Supprime toutes les autres boîtes qui se superposent trop avec A (ici B et C disparaissent).
3. Passe à la boîte restante suivante (un autre piéton !).

### 5.3 Le Transfer Learning & `freeze=10`

Entraîner un réseau de neurones en partant de zéro demanderait **des centaines de milliers de photos** et **des jours de GPU**.
Avec le **Transfer Learning**, on part du fichier **`yolov8n.pt`** (`n` = *nano*, le plus léger, **6.18 Mo**, ~3.1 millions de paramètres), **déjà pré-entraîné** par Ultralytics sur le gigantesque dataset COCO.

**Analogie** : tu veux former quelqu'un à devenir radiologue. Tu ne prends pas un bébé qui ne sait pas voir — tu prends un **adulte qui sait déjà reconnaître les formes et les ombres**, et tu lui apprends juste à repérer les anomalies sur des radios.

- **`freeze=10`** : on **gèle** les 10 premières couches du **Backbone** (elles savent déjà détecter des bords et des textures — pas besoin de les modifier !) et on entraîne uniquement la fin (**Neck + Head**).
- Résultat : beaucoup plus rapide sur CPU et moins de risque d'**overfitting** (*surapprentissage* : quand l'IA apprend les photos de `train/` par cœur sans savoir généraliser aux nouvelles photos).

### 5.4 Les 3 erreurs (*losses*) que YOLO essaie de réduire

Pendant l'entraînement, tu as vu ces 3 colonnes baisser petit à petit dans le terminal :
1. **`box_loss`** : est-ce que la boîte est bien centrée et à la bonne taille sur le piéton ?
2. **`cls_loss`** : est-ce que l'IA est bien confiante que c'est un `pedestrian` (et pas un poteau) ?
3. **`dfl_loss`** : est-ce que les 4 bords exacts (gauche, haut, droite, bas) sont précis au pixel près ?

Plus ces 3 nombres descendent (sur `train` **et** sur `val`), mieux l'IA apprend !

### 5.5 Dictionnaire des hyperparamètres (`src/train.py`)

| Mot dans le code | Traduction simple | Notre valeur (CPU) | Valeur conseillée (GPU Colab) |
|---|---|---:|---:|
| `epochs` | Combien de fois l'IA relit **tout** le dossier `train/` | `12` | `50–100` |
| `batch` | Combien d'images elle regarde **en même temps** avant de se corriger | `16` | `16–32` |
| `imgsz` | Taille de redimensionnement carré de chaque image | `512` | `640` |
| `patience` | Si `val` ne s'améliore pas pendant X époques, arrêter automatiquement (*Early Stopping*) | `6` | `15–20` |
| `lr` | Vitesse d'ajustement des poids (*Learning Rate*) — trop grand = instable, trop petit = lent | `auto` (`0.002`) | `auto` |
| `optimizer` | L'algorithme mathématique qui ajuste les poids | `AdamW` | `auto` |
| `mosaic` | Colle 4 photos réduites en 1 seule pour habituer l'IA aux petits objets et aux coupes | `1.0` | `1.0` |
| `seed=42` | Graine aléatoire fixe : relancer le script donne exactement les mêmes résultats | `42` | `42` |

### 5.6 Lecture commentée de notre vrai [`src/train.py`](file:///home/zilyass/Desktop/pedestrian_crosswalk_ai/src/train.py)

```python
import argparse           # Permet de passer des options en ligne de commande (--epochs 12)
import shutil             # Permet de copier des fichiers
from ultralytics import YOLO

def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 pedestrian detector.")
    parser.add_argument("--epochs", type=int, default=12)     # ex: python -m src.train --epochs 20
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--freeze", type=int, default=10)
    parser.add_argument("--device", type=str, default="cpu")  # "0" pour GPU NVIDIA
    return parser.parse_args()

def main():
    args = parse_args()
    model = YOLO("yolov8n.pt")  # Charge le modèle pré-entraîné COCO

    train_results = model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        freeze=args.freeze,
        device=args.device,
        amp=False if args.device == "cpu" else True,  # FP16 utile seulement sur GPU
        plots=True,             # Génère automatiquement courbes & matrice de confusion
        seed=42,                # Reproductibilité
    )
    # Copie automatiquement le meilleur checkpoint (best.pt) vers models/best.pt
    shutil.copy2(best_src, MODEL_PATH)
```

> [!NOTE]
> **Petit détail Python** : pourquoi on lance `python -m src.train` avec **`-m`** (et pas `python src/train.py`) ?
> Parce que `src/train.py` utilise un *import relatif* (`from .config import DATA_YAML`). Le drapeau `-m` dit à Python : « exécute `train.py` **en tant que module du package `src`** ».

---

## Chapitre 6 — Évaluer son IA honnêtement (calculs à la main + nos vrais scores)

### 6.1 Comprendre l'IoU avec un calcul fait à la main

**IoU (*Intersection over Union*)** mesure à quel point la boîte dessinée par l'IA se superpose avec la vraie boîte dessinée par l'humain.

$$\text{IoU} = \frac{\text{Surface commune (Intersection)}}{\text{Surface totale combinée (Union)}}$$

**Exemple concret en pixels :**
- Vraie boîte humain $A$ : `(100, 100)` → `(200, 300)`
  - Largeur = $100$, Hauteur = $200$ → **Aire($A$) = $100 \times 200 = 20\,000$**
- Boîte prédite IA $B$ : `(120, 110)` → `(220, 300)`
  - Largeur = $100$, Hauteur = $190$ → **Aire($B$) = $100 \times 190 = 19\,000$**

**1. Intersection (zone où les 2 se chevauchent) :**
- $x_{\text{left}} = \max(100, 120) = 120$ et $x_{\text{right}} = \min(200, 220) = 200$ → largeur = $80$
- $y_{\text{top}} = \max(100, 110) = 110$ et $y_{\text{bottom}} = \min(300, 300) = 300$ → hauteur = $190$
- **Aire(Intersection) = $80 \times 190 = 15\,200$**

**2. Union (surface totale sans compter le chevauchement 2 fois) :**
$$\text{Aire(Union)} = 20\,000 + 19\,000 - 15\,200 = 23\,800$$

**3. Résultat IoU :**
$$\text{IoU} = \frac{15\,200}{23\,800} \approx \mathbf{0.64} \text{ (64 \%)}$$

- Comme $0.64 \ge 0.50$, la détection est comptée comme **réussie (True Positive)** au seuil `IoU@50` !
- Mais au seuil très strict `IoU@75`, elle serait comptée comme ratée.

### 6.2 TP, TN, FP, FN sur un mini-exemple de 10 photos de passage piéton

Pour décider si un passage piéton est **`3amr` (1)** ou **`khawi` (0)**, il existe exactement **4 cas possibles** :

| Code | Nom complet | Réalité (Humain) | Prédiction IA | Exemple concret |
|---|---|---|---|---|
| **TP** | *True Positive* (Vrai Positif) | `3amr` (piéton présent) | `3amr` | Piéton présent, l'IA dit **STOP** ✅ |
| **TN** | *True Negative* (Vrai Négatif) | `khawi` (route vide) | `khawi` | Route vide, l'IA dit **VOIE LIBRE** ✅ |
| **FP** | *False Positive* (Fausse Alarme) | `khawi` (route vide) | `3amr` | Un poteau / chien pris pour un piéton ⚠️ |
| **FN** | *False Negative* (Raté dangereux !) | `3amr` (piéton présent) | `khawi` | Un vrai piéton est là, l'IA ne le voit pas ❌ |

**Supposons que sur 10 photos de test**, l'IA obtienne : `TP = 5`, `TN = 3`, `FP = 1`, `FN = 1` :

1. **Accuracy** *(% total de bonnes réponses)* :
   $$\text{Accuracy} = \frac{TP + TN}{\text{Total}} = \frac{5 + 3}{10} = \mathbf{80\%}$$
2. **Precision** *(quand l'IA dit « 3amr », a-t-elle raison ?)* :
   $$\text{Precision} = \frac{TP}{TP + FP} = \frac{5}{5 + 1} = \mathbf{83.3\%}$$
3. **Recall** *(parmi tous les vrais cas « 3amr », combien en a-t-elle trouvés ?)* :
   $$\text{Recall} = \frac{TP}{TP + FN} = \frac{5}{5 + 1} = \mathbf{83.3\%}$$
4. **F1-Score** *(moyenne équilibrée entre Precision et Recall)* :
   $$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = 2 \cdot \frac{0.833 \times 0.833}{0.833 + 0.833} = \mathbf{83.3\%}$$

> [!TIP]
> **En Darija** : *F l'sécurité dyal tri9, **FN (ma chaftch l'piéton)** khtar bzaf mn **FP (wa9fat 3la walou)** ! Donc dima nta7tajo **Recall 3ali** — ghir ma ykounch 3ndna bzzaf dyal FP.*

### 6.3 Que veulent dire `mAP@50` et `mAP@50-95` ?

- **`AP` (*Average Precision*)** : mesure globale de la courbe Precision–Recall quand on fait varier le seuil de confiance de `0` à `1`. Plus elle est proche de `1.0` (`100 %`), meilleur est le modèle.
- **`mAP@50`** : moyenne des AP sur toutes les classes au seuil **$\text{IoU} = 0.50$** (boîte bien placée à au moins 50 %).
- **`mAP@50-95`** : moyenne beaucoup **plus sévère** sur 10 seuils : `0.50, 0.55, 0.60, ..., 0.95`. Une boîte doit être ultra-précise pour avoir un bon score !

### 6.4 Lecture de nos vrais scores vérifiés ([`eval_metrics.json`](file:///home/zilyass/Desktop/pedestrian_crosswalk_ai/results/eval_metrics.json))

**1. Qualité du détecteur YOLOv8n (sur des images jamais vues en entraînement) :**

| Split | Images | Boîtes | `mAP@50` | `mAP@50-95` | Precision | Recall | Vitesse CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`test` standard** | 178 | 274 | **71.5 %** | **48.1 %** | **80.3 %** | **61.1 %** | **19.4 ms** |
| **`test_hard` (KITTI occlus/lointains)** | 120 | 445 | **43.5 %** | **18.2 %** | **59.1 %** | **43.2 %** | **11.9 ms** |

**Pourquoi `test_hard` est plus bas que `test` ?**
C'est tout à fait normal et honnête : `test_hard` contient **uniquement** des piétons partiellement cachés derrière des voitures/arbres, coupés au bord de l'image ou très petits (`< 45 px` de haut !). Et nous n'avons entraîné que **12 époques en 512 px sur CPU** avec le backbone gelé (`freeze=10`).

**2. Qualité de la décision binaire `3amr` vs `khawi` (178 images `test`) :**

| Seuil `conf` | Accuracy | Precision | Recall | F1 | TP / TN / FP / FN | Interprétation simple |
|---:|---:|---:|---:|---:|---|---|
| **`0.25`** | **82.0 %** | 92.9 % | **78.5 %** | **85.1 %** | 91 / 55 / 7 / 25 | **Recommandé (meilleur F1)** — bon équilibre sécurité |
| `0.30` | 80.9 % | 95.6 % | 74.1 % | 83.5 % | 86 / 58 / 4 / 30 | Plus strict : coupe les faux positifs faibles (ex: chien) |
| `0.35` | 79.8 % | 96.5 % | 71.6 % | 82.2 % | 83 / 59 / 3 / 33 | Très fiable quand il dit `3amr` |
| **`0.45`** | 79.8 % | **100.0 %** | 69.0 % | 81.6 % | 80 / 62 / **0** / 36 | **Zéro fausse alarme**, mais rate 11 piétons de plus qu'à `0.25` |

---

## Chapitre 7 — Transformer des boîtes en intelligence : Logique `3amr` / `khawi`

### 7.1 Pourquoi le *foot-point* (point des pieds) est plus malin que le centre

YOLO nous renvoie juste des boîtes `[x1, y1, x2, y2]`.
Imagine un piéton debout **sur le trottoir**, juste devant la ligne du passage piéton :
- **Sa tête / son torse** peuvent dépasser dans la zone du passage piéton à cause de la perspective de la caméra.
- **Ses pieds** (`y2`, tout en bas de la boîte), eux, touchent réellement le sol !

Dans [`src/crosswalk_analyzer.py`](file:///home/zilyass/Desktop/pedestrian_crosswalk_ai/src/crosswalk_analyzer.py), nous vérifions donc **3 points au niveau des pieds** :
- Le milieu des pieds : `((x1 + x2) / 2, y2)`
- Le coin gauche des pieds : `(x1, y2)`
- Le coin droit des pieds : `(x2, y2)`

La fonction **`cv2.pointPolygonTest(roi_poly, (px, py), False)`** répond simplement :
- **`> 0`** : le point est **dedans** la zone du passage piéton !
- **`== 0`** : le point est **sur la bordure**.
- **`< 0`** : le point est **dehors**.

### 7.2 Les 3 états de notre système (`stateDiagram`)

```mermaid
stateDiagram-v2
    [*] --> Analyse: Image ou frame vidéo
    Analyse --> VIDE: pedestrian_count == 0
    Analyse --> OCCUPE: "(mode Scène complète & count > 0) OU (mode ROI & in_zone > 0)"
    Analyse --> ATTENTION: "mode ROI & in_zone == 0 & pedestrian_count > 0"

    VIDE: Crosswalk khawi | VOIE LIBRE (Vert)
    ATTENTION: Piéton qrib men crosswalk (Orange)
    OCCUPE: Crosswalk 3amr | STOP (Rouge)
```

### 7.3 Walkthrough commenté de `CrosswalkAnalyzer.analyze_bgr()`

```python
def analyze_bgr(self, image_bgr, conf=0.35, use_roi=False, roi_norm=None):
    # 1. Récupérer hauteur (h) et largeur (w) de l'image
    h, w = image_bgr.shape[:2]

    # 2. Transformer le trapèze ROI normalisé [0..1] en coordonnées pixels
    roi_poly = self._scale_roi(active_roi, w, h) if use_roi else None

    # 3. Lancer la prédiction YOLOv8 et chronométrer le temps en ms
    t0 = time.perf_counter()
    results = self.model.predict(source=image_bgr, imgsz=self.imgsz, conf=conf, device=self.device, verbose=False)
    inference_ms = (time.perf_counter() - t0) * 1000.0

    # 4. Parcourir toutes les boîtes trouvées par YOLO
    detections = []
    boxes = results[0].boxes
    if boxes is not None and len(boxes) > 0:
        # .cpu().numpy() convertit les tenseurs PyTorch en simples tableaux NumPy
        for xyxy, c, cls_id in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()):
            x1, y1, x2, y2 = [float(v) for v in xyxy]
            in_zone = self._is_box_in_roi(x1, y1, x2, y2, roi_poly) if use_roi else True
            detections.append({
                "class_name": "pedestrian",
                "confidence": round(float(c), 4),
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "in_crosswalk": in_zone,
            })

    # 5. Trier du plus confiant au moins confiant
    detections.sort(key=lambda d: d["confidence"], reverse=True)

    # 6. Prendre la décision métier (3amr / ATTENTION / khawi)
    pedestrian_count = len(detections)
    in_zone_count = sum(1 for d in detections if d["in_crosswalk"])
    ...
```

Et pour dessiner le **trapèze transparent** coloré sur la route :
```python
overlay = canvas.copy()                        # On fait une copie temporaire
cv2.fillPoly(overlay, [roi_poly], color)       # On remplit le trapèze sur la copie
cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)  # 22% couleur + 78% image originale = transparence !
```

### 7.4 Un bug très instructif repéré visuellement (`04_bristol_occupied_roi.jpg`)

Lors de l'inspection visuelle de nos prédictions, nous avons vu un détail génial :
- Sur `04_bristol_occupied_roi.jpg` (`854×480`), **2 piétons très proches** avaient leurs pieds coupés tout en bas de la photo (`y2 = 480 px`).
- Or, le bas de notre polygone `DEFAULT_ROI_NORM` dans [`src/config.py`](file:///home/zilyass/Desktop/pedestrian_crosswalk_ai/src/config.py) s'arrêtait à `y = 0.98`, soit **`0.98 × 480 = 470 px`**.
- Résultat : leurs *foot-points* (`y2 = 480`) tombaient **10 pixels en dessous** du polygone, donc l'IA a affiché **`ATTENTION`** au lieu de **`OCCUPE`** ! *(Tu vas pouvoir corriger ça toi-même dans le Mini-TP n°2 au Chapitre 9 !)*

---

## Chapitre 8 — Déployer son IA : CLI, Vidéo/Webcam, API FastAPI & Interface Web

### 8.1 C'est quoi une API REST ? (Analogie du restaurant)

- **Toi (Navigateur Web / `index.html`)** = le **client** assis à table.
- **FastAPI (`src/app.py`)** = le **serveur** qui prend ta commande, va en cuisine, et revient avec l'assiette.
- **YOLOv8 (`CrosswalkAnalyzer`)** = le **chef cuisinier** qui prépare la réponse.

```mermaid
flowchart LR
    C["Navigateur Web<br/>(src/static/index.html)"] -- "POST /api/predict<br/>(photo + conf + use_roi)" --> S["Serveur FastAPI<br/>(src/app.py)"]
    S -- "Appelle analyze_bgr()" --> M["Modèle YOLOv8n<br/>(chargé 1 seule fois en RAM)"]
    M -- "Image annotée + JSON" --> S
    S -- "Réponse HTTP 200<br/>(JSON + JPEG Base64)" --> C
```

### 8.2 Les 3 astuces pro utilisées dans [`src/app.py`](file:///home/zilyass/Desktop/pedestrian_crosswalk_ai/src/app.py)

1. **`@asynccontextmanager lifespan`** : charge `models/best.pt` **une seule fois** quand le serveur démarre. Si tu le chargeais à l'intérieur de `/api/predict`, chaque photo prendrait 2 secondes de trop !
2. **`POST /api/predict` avec `Form` / `UploadFile`** : reçoit n'importe quelle photo uploadée par l'utilisateur (`np.frombuffer` + `cv2.imdecode`, sans même devoir écrire un fichier temporaire sur le disque !).
3. **Encodage Base64** : convertit l'image annotée (JPEG binaire) en une longue chaîne de texte `"data:image/jpeg;base64,/9j/4AAQ..."` que HTML peut afficher directement dans `<img src="..." />` !

### 8.3 Comment fonctionne une vidéo (`src/predict.py`)

Une vidéo n'est rien d'autre qu'**une boucle `while` qui lit des images (frames) une par une** (souvent 25 ou 30 images par seconde) :

```python
cap = cv2.VideoCapture("route.mp4")            # Ouvre la vidéo (ou 0 pour la webcam)
while True:
    ok, frame = cap.read()                     # Lit l'image suivante
    if not ok:                                 # Plus d'images -> fin de la vidéo !
        break
    annotated, res = analyzer.analyze_bgr(frame, conf=0.25, use_roi=True)
    writer.write(annotated)                    # Écrit l'image annotée dans le .mp4 de sortie
cap.release()
writer.release()
```

### 8.4 Lancer toi-même le projet (copier-coller)

**Lancer l'interface Web :**
```bash
cd ~/Desktop/pedestrian_crosswalk_ai
.venv/bin/uvicorn src.app:app --host 127.0.0.1 --port 8000
```
Puis ouvre **http://127.0.0.1:8000** dans ton navigateur.

**Lancer en ligne de commande (CLI) sur une photo ou une vidéo :**
```bash
cd ~/Desktop/pedestrian_crosswalk_ai
.venv/bin/python -m src.predict --source /chemin/vers/photo.jpg
.venv/bin/python -m src.predict --source /chemin/vers/video.mp4 --use-roi
```

---

## Chapitre 9 — Mini-TPs guidés, Checklist universelle, Soutenance & Glossaire A→Z

### 9.1 4 Mini-TPs pratiques pour maîtriser le projet pour de vrai

1. **TP 1 (5 min) — Tester la CLI** : lance `src.predict` sur une image vide et une image avec piétons de `clean_dataset/test/images/`, puis ouvre le fichier généré `results/predictions/predictions.json` et observe les clés (`status`, `pedestrian_count`, `bbox`, `inference_ms`).
2. **TP 2 (10 min) — Corriger le cas réel Bristol ROI** : ouvre [`src/config.py`](file:///home/zilyass/Desktop/pedestrian_crosswalk_ai/src/config.py), change les deux derniers points de `DEFAULT_ROI_NORM` de `0.98` à `1.00`, relance `src.predict --source ~/Desktop/crosswalk_dataset/clean_dataset/test/images/br_000790.jpg --use-roi`, et constate qu'il passe bien de **`ATTENTION`** à **`OCCUPE (3amr)`** !
3. **TP 3 (5 min) — Expérimenter le seuil `conf`** : dans l'interface Web (`http://127.0.0.1:8000`), clique sur `KITTI Hard — Occlus/Lointains` et déplace le slider de `0.15` à `0.60`. Note combien de piétons disparaissent et à quel seuil le petit faux positif (chien) disparaît.
4. **TP 4 (30 min, bonus GPU) — Passer à `85%+` de `mAP@50`** : compresse `clean_dataset/` en `.zip`, uploade-le sur **Google Colab** (GPU T4 gratuit), et lance :
   ```bash
   python -m src.train --model yolov8s.pt --epochs 60 --imgsz 640 --batch 16 --freeze 0 --device 0
   ```
   Remplace ensuite `models/best.pt` par le nouveau poids obtenu et relance `python -m src.evaluate` !

### 9.2 Checklist universelle (pour n'importe quel futur projet Vision IA)

- [ ] Ai-je choisi la bonne tâche (**Classification** vs **Détection** vs **Segmentation**) ?
- [ ] Ai-je **regardé visuellement** des images de chaque source + des boîtes dessinées dessus ?
- [ ] Ai-je supprimé les doublons, images floues/retournées et datasets hors-sujet ?
- [ ] Ai-je inclus de **vrais négatifs propres** (sans objets ambigus non annotés) ?
- [ ] Mon split `train / val / test` est-il **sans fuite** (blocs temporels si vidéo) ?
- [ ] Ai-je vérifié par script : correspondance 1-à-1 image/label et coordonnées dans `[0, 1]` ?
- [ ] Ai-je entraîné avec **Transfer Learning** (`yolov8n.pt`) et un `seed` fixe ?
- [ ] Ai-je évalué les métriques ML (`mAP@50`, `mAP@50-95`) **et** métier (`Accuracy`, `F1`, `FP`/`FN`) ?
- [ ] Mon code est-il séparé proprement (`config`, `analyzer`, `train`, `evaluate`, `predict`, `app`) ?
- [ ] Ai-je un `README.md` clair pour qu'un autre puisse lancer mon projet en 2 commandes ?

### 9.3 6 Questions classiques du Prof / Jury (et réponses prêtes)

1. **« Pourquoi YOLOv8 plutôt qu'un CNN classique (ResNet) ? »**
   > *Un CNN de classification ne donne qu'un seul label global : il ne localise ni ne compte les piétons. YOLOv8 est un détecteur temps réel (19.4 ms/image sur CPU) qui retourne chaque boîte `[x1, y1, x2, y2]` et sa confiance, ce qui permet de vérifier si les pieds sont dans la zone du passage piéton.*
2. **« Pourquoi ne pas avoir mélangé aléatoirement les images de Bristol ? »**
   > *Parce qu'elles viennent d'une seule vidéo continue. Un mélange aléatoire crée du **temporal data leakage** : des frames quasi identiques se retrouvent dans `train` et `test`. Les blocs temporels contigus (`5–704` / `705–789` / `790–875`) garantissent un test honnête.*
3. **« Pourquoi avez-vous supprimé INRIA, CDSet, Roboflow et Hazy ? »**
   > *Audit qualité : CDSet annote les bandes blanches et non les piétons ; INRIA fournit des crops de classification sans boîtes ; Roboflow était un doublon `224×224` de Penn-Fudan ; et Hazy avait >70 % d'images `<256 px` dont plusieurs retournées à 90°/180°. Nous les avons remplacés par 4 shards HD de KITTI.*
4. **« Pourquoi `mAP@50` vaut `71.5 %` sur `test` et `43.5 %` sur `test_hard` ? »**
   > *`test_hard` ne regroupe que des piétons KITTI fortement occlus, tronqués ou très petits (`<45 px`). Avec un petit modèle `yolov8n` à `512 px` sur CPU (12 époques, backbone gelé), ces cas sont plus durs. Un fine-tuning complet sur GPU à `640 px` avec `yolov8s` améliore nettement ce score.*
5. **« Quel seuil de confiance utiliser en vrai ? »**
   > *`0.25` maximise le F1 (`85.1 %`, Accuracy `82.0 %`). En sécurité routière, manquer un piéton (FN) est beaucoup plus grave qu'une fausse alarme (FP), donc un seuil plus bas est préférable à `0.45` (qui donne `100 %` de précision mais rate plus de piétons).*
6. **« Comment passez-vous de simples boîtes à `OCCUPE (3amr)` / `ATTENTION` / `VIDE (khawi)` ? »**
   > *Nous testons les points d'appui des pieds (`(cx, y2)`, `(x1, y2)`, `(x2, y2)`) contre le polygone du passage piéton via `cv2.pointPolygonTest` : dedans → `OCCUPE (STOP)`, dehors mais présent → `ATTENTION`, aucun piéton → `VIDE (VOIE LIBRE)`.*

### 9.4 Glossaire débutant de A à Z

| Terme | Définition simple (1–2 phrases) |
|---|---|
| **API REST** | Interface permettant à un site Web d'envoyer des requêtes HTTP (ex: une photo) à un serveur Python et de recevoir du JSON en réponse. |
| **Backbone** | Première partie du réseau de neurones (ex: CSPDarknet) qui apprend à extraire bords, textures et formes. |
| **Base64** | Méthode qui transforme des données binaires (comme un JPEG) en texte ASCII pour les transporter dans du JSON. |
| **Batch** | Petit paquet d'images (ex: `16`) traitées ensemble avant de mettre à jour les poids du modèle. |
| **BGR vs RGB** | Ordre des couleurs d'un pixel : OpenCV utilise Bleu-Vert-Rouge (`BGR`), tandis que le Web/PIL utilise Rouge-Vert-Bleu (`RGB`). |
| **Bounding Box** | Rectangle `[x1, y1, x2, y2]` entourant un objet détecté dans une image. |
| **Clamp** | Ramener de force une coordonnée qui dépasse les bornes dans l'intervalle valide `[0, max]`. |
| **COCO** | Célèbre grand dataset public (80 classes dont `person`) utilisé pour pré-entraîner YOLOv8. |
| **Confiance (`conf`)** | Score entre `0` et `1` indiquant à quel point le modèle est sûr que la boîte contient bien un objet. |
| **Data Leakage** | Erreur grave où des infos du `test` fuient dans `train` (doublons, frames vidéo voisines), faussant les scores. |
| **Epoch** | Un passage complet du modèle sur **toutes** les images du dossier `train/`. |
| **Early Stopping (`patience`)** | Arrêt automatique de l'entraînement si le score sur `val/` cesse de s'améliorer. |
| **F1-Score** | Moyenne harmonique entre Precision et Recall ; idéale quand les classes sont un peu déséquilibrées. |
| **False Negative (FN)** | Piéton réellement présent mais raté par l'IA (cas le plus dangereux en sécurité routière). |
| **False Positive (FP)** | Fausse alarme : l'IA détecte un piéton alors qu'il n'y a personne (ex: un chien ou un poteau). |
| **Fine-tuning / Freeze** | Adapter un modèle pré-entraîné à ses données ; `freeze=10` bloque les 10 premières couches pour aller plus vite. |
| **Foot-point** | Milieu du bas de la boîte `((x1+x2)/2, y2)`, représentant l'endroit où les pieds touchent le sol. |
| **Ground Truth** | La vérité terrain : les vraies annotations vérifiées par des humains (référence pour calculer l'erreur). |
| **Inference** | Phase d'utilisation du modèle déjà entraîné pour faire des prédictions sur de nouvelles images. |
| **IoU** | *Intersection over Union* : ratio de chevauchement entre deux rectangles (`0` = aucun contact, `1` = identiques). |
| **Loss** | Chiffre mesurant l'erreur du modèle ; le but de l'entraînement est de la faire baisser. |
| **`mAP@50`** | Score standard de détection d'objets (0 à 1) mesurant la précision moyenne quand `IoU >= 0.50`. |
| **NMS** | *Non-Maximum Suppression* : étape qui supprime les boîtes en double autour du même objet. |
| **Overfitting** | Surapprentissage : l'IA mémorise `train/` par cœur et échoue sur de nouvelles photos (`test/`). |
| **Parquet** | Format de fichier binaire compact très utilisé sur Hugging Face pour stocker des datasets complets. |
| **Pixel** | Plus petit point coloré d'une image, représenté par 3 nombres entre `0` et `255`. |
| **ROI** | *Region Of Interest* : sous-zone précise de l'image (ex: le trapèze du passage piéton) sur laquelle on applique une règle métier. |
| **Seed** | Nombre entier fixe (`42`) rendant le hasard reproductible à chaque exécution. |
| **Tensor** | Tableau multidimensionnel optimisé utilisé par PyTorch pour les calculs rapides. |
| **Transfer Learning** | Réutiliser un modèle déjà entraîné sur des millions d'images au lieu de repartir de zéro. |
| **`.venv`** | Environnement Python virtuel isolé contenant les packages exacts d'un projet sans polluer le système. |
