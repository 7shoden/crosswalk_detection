# Pedestrian Detection & Crosswalk Occupancy AI (`OCCUPÉ` / `VIDE`)

Projet IA complet basé sur **YOLOv8n** pour :
1. **Détecter les piétons** dans une image, une vidéo ou un flux webcam (`class 0: pedestrian`).
2. **Déterminer l'état d'occupation du crosswalk** : **`OCCUPÉ` / `STOP`** ou **`VIDE` / `VOIE LIBRE`** (avec un état intermédiaire **`ATTENTION`** en mode `ROI`).

## Architecture du projet

```text
crosswalk_detection/
├── models/
│   └── best.pt                  # Modèle YOLOv8n entraîné (6.18 MB)
├── src/
│   ├── config.py                # Chemins, confidence threshold par défaut, ROI normalisée
│   ├── crosswalk_analyzer.py    # Pedestrian detection + logique OCCUPÉ/VIDE + HUD overlay
│   ├── train.py                 # Script de training YOLOv8
│   ├── evaluate.py              # Évaluation mAP + occupancy binaire + 8 exemples
│   ├── predict.py               # CLI (image / dossier / vidéo / webcam)
│   ├── app.py                   # Serveur FastAPI (REST API + Web UI)
│   └── static/index.html        # Interface Web interactive (dark mode)
├── results/
│   ├── eval_metrics.json        # Métriques complètes vérifiées
│   ├── train_summary.json       # Résumé du training
│   ├── sample_predictions/      # 8 images annotées (test & test_hard)
│   └── runs/                    # Logs et courbes Ultralytics
├── requirements.txt
└── README.md
```

## Deux modes d'analyse (`OCCUPÉ` / `VIDE`)

- **Scène complète (défaut)** : s'il y a au moins 1 piéton détecté dans l'image → **`CROSSWALK OCCUPÉ | STOP`**, sinon → **`CROSSWALK VIDE | VOIE LIBRE`**.
- **Zone Crosswalk (`ROI`)** : vérifie si le `foot-point` (`(cx, y2)`, `(x1, y2)`, `(x2, y2)`) tombe dans le trapèze du crosswalk :
  - Piéton dans la zone → **`CROSSWALK OCCUPÉ | STOP`** (rouge)
  - Piéton détecté hors zone → **`ATTENTION | Piéton à proximité`** (orange)
  - Aucun piéton → **`CROSSWALK VIDE | VOIE LIBRE`** (vert)

## Résultats d'évaluation vérifiés

Entraîné sur **`../crosswalk_dataset/clean_dataset`** (`1,425` `train` / `175` `val` / `178` `test` / `120` `test_hard`) — `yolov8n.pt`, `12 epochs`, `imgsz=512`, `freeze=10`, CPU (**31.3 min**).

### 1. Object Detection (YOLOv8n)

| Split | Images | Boxes | `mAP@50` | `mAP@50-95` | `Precision` | `Recall` | `Inference` CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`test` standard** | 178 | 274 | **71.5%** | **48.1%** | **80.3%** | **61.1%** | **19.4 ms** |
| **`test_hard` (KITTI occlus/lointains)** | 120 | 445 | **43.5%** | **18.2%** | **59.1%** | **43.2%** | **11.9 ms** |

### 2. Décision binaire (`OCCUPÉ` vs `VIDE`, 178 images `test`)

| Threshold `conf` | `Accuracy` | `Precision` | `Recall` | `F1-Score` | `TP / TN / FP / FN` |
|---:|---:|---:|---:|---:|---|
| **`0.25` (recommandé F1)** | **82.0%** | **92.9%** | **78.5%** | **85.1%** | 91 / 55 / 7 / 25 |
| `0.30` | 80.9% | 95.6% | 74.1% | 83.5% | 86 / 58 / 4 / 30 |
| `0.35` | 79.8% | 96.5% | 71.6% | 82.2% | 83 / 59 / 3 / 33 |
| `0.45` | 79.8% | **100.0%** | 69.0% | 81.6% | 80 / 62 / 0 / 36 |

## Utilisation

### 1. Lancer l'interface Web (`FastAPI`)
```bash
cd crosswalk_detection
.venv/bin/python -m uvicorn src.app:app --host 127.0.0.1 --port 8000
```
Puis ouvrir **http://127.0.0.1:8000** dans le navigateur (upload d'image, 6 exemples en 1 clic, slider `conf`, toggle **Scène complète / Zone Crosswalk ROI**).

### 2. Utiliser en ligne de commande (`CLI`)
```bash
cd crosswalk_detection

# Sur une image (scène complète)
.venv/bin/python -m src.predict --source /chemin/vers/image.jpg

# Sur un dossier avec mode Zone Crosswalk (ROI)
.venv/bin/python -m src.predict --source /chemin/vers/dossier/ --use-roi

# Sur une vidéo ou la webcam (0)
.venv/bin/python -m src.predict --source /chemin/vers/video.mp4
.venv/bin/python -m src.predict --source 0 --use-roi
```

### 3. Ré-entraîner (plus d'`epochs` sur GPU / Google Colab)
```bash
cd crosswalk_detection
.venv/bin/python -m src.train --epochs 50 --imgsz 640 --batch 16 --freeze 0 --device 0
.venv/bin/python -m src.evaluate
```
