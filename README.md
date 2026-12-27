# Pedestrian Detection & Crosswalk Occupancy AI (`3amr` / `khawi`)

Projet IA complet basé sur **YOLOv8n** pour :
1. **Détecter les piétons** dans une image, vidéo ou flux webcam (`class 0: pedestrian`).
2. **Déterminer l'état du passage piéton** : **`OCCUPE (Crosswalk 3amr)` / `STOP`** ou **`VIDE (Crosswalk khawi)` / `VOIE LIBRE`** (plus **`ATTENTION`** en mode zone ROI).

## Architecture du projet

```text
pedestrian_crosswalk_ai/
├── models/
│   └── best.pt                  # Modèle YOLOv8n entraîné (6.18 MB)
├── src/
│   ├── config.py                # Chemins, seuil par défaut, zone ROI normalisée
│   ├── crosswalk_analyzer.py    # Détection piétons + logique 3amr/khawi + overlay HUD
│   ├── train.py                 # Script d'entraînement YOLOv8
│   ├── evaluate.py              # Évaluation mAP + occupation binaire + 8 exemples
│   ├── predict.py               # CLI (image / dossier / vidéo / webcam)
│   ├── app.py                   # Serveur FastAPI (API + UI web)
│   └── static/index.html        # Interface web moderne (mode sombre)
├── results/
│   ├── eval_metrics.json        # Métriques complètes vérifiées
│   ├── train_summary.json       # Résumé de l'entraînement
│   ├── sample_predictions/      # 8 images annotées (test & test_hard)
│   └── runs/                    # Logs & courbes Ultralytics
├── requirements.txt
└── README.md
```

## Deux modes de détection (`3amr` / `khawi`)

- **Scène complète (défaut)** : s'il y a au moins 1 piéton détecté dans l'image → **`OCCUPE (Crosswalk 3amr) | STOP`**, sinon → **`VIDE (Crosswalk khawi) | VOIE LIBRE`**.
- **Zone Crosswalk (ROI)** : vérifie si le point d'appui des pieds (`(cx, y2)`, `(x1, y2)`, `(x2, y2)`) tombe dans le trapèze du passage piéton :
  - Piéton dans la zone → **`OCCUPE (Crosswalk 3amr) | STOP`** (rouge)
  - Piéton détecté hors zone → **`ATTENTION | Pieton qrib`** (orange)
  - Aucun piéton → **`VIDE (Crosswalk khawi) | VOIE LIBRE`** (vert)

## Résultats d'évaluation vérifiés

Entraîné sur **`/home/zilyass/Desktop/crosswalk_dataset/clean_dataset`** (`1,425` train / `175` val / `178` test / `120` test_hard) — `yolov8n.pt`, `12 epochs`, `imgsz=512`, `freeze=10`, CPU (**31.3 min**).

### 1. Détection d'objets (YOLOv8n)

| Split | Images | Boxes | `mAP@50` | `mAP@50-95` | Precision | Recall | Vitesse CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`test` (standard)** | 178 | 274 | **71.5%** | **48.1%** | **80.3%** | **61.1%** | **19.4 ms** |
| **`test_hard` (KITTI occlus/lointains)** | 120 | 445 | **43.5%** | **18.2%** | **59.1%** | **43.2%** | **11.9 ms** |

### 2. Décision binaire (`OCCUPE / 3amr` vs `VIDE / khawi`, 178 images `test`)

| Seuil `conf` | Accuracy | Precision | Recall | F1 | TP / TN / FP / FN |
|---:|---:|---:|---:|---:|---|
| **`0.25` (recommandé F1)** | **82.0%** | **92.9%** | **78.5%** | **85.1%** | 91 / 55 / 7 / 25 |
| `0.30` | 80.9% | 95.6% | 74.1% | 83.5% | 86 / 58 / 4 / 30 |
| `0.35` | 79.8% | 96.5% | 71.6% | 82.2% | 83 / 59 / 3 / 33 |
| `0.45` | 79.8% | **100.0%** | 69.0% | 81.6% | 80 / 62 / 0 / 36 |

## Utilisation

### 1. Lancer l'interface Web (FastAPI)
```bash
cd ~/Desktop/pedestrian_crosswalk_ai
.venv/bin/uvicorn src.app:app --host 127.0.0.1 --port 8000
```
Puis ouvrir **http://127.0.0.1:8000** dans le navigateur (upload d'image, 6 exemples en 1 clic, slider de confiance, toggle **Scène complète / Zone Crosswalk ROI**).

### 2. Utiliser en ligne de commande (CLI)
```bash
cd ~/Desktop/pedestrian_crosswalk_ai

# Sur une image (scène complète)
.venv/bin/python -m src.predict --source /chemin/vers/image.jpg

# Sur un dossier avec mode Zone Crosswalk (ROI)
.venv/bin/python -m src.predict --source /chemin/vers/dossier/ --use-roi

# Sur une vidéo ou la webcam (0)
.venv/bin/python -m src.predict --source /chemin/vers/video.mp4
.venv/bin/python -m src.predict --source 0 --use-roi
```

### 3. Ré-entraîner (plus d'époques sur GPU / Google Colab)
```bash
cd ~/Desktop/pedestrian_crosswalk_ai
.venv/bin/python -m src.train --epochs 50 --imgsz 640 --batch 16 --freeze 0 --device 0
.venv/bin/python -m src.evaluate
```
