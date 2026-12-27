"""Central configuration for the Pedestrian Detection & Crosswalk Occupancy AI."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = Path("/home/zilyass/Desktop/crosswalk_dataset/clean_dataset")
DATA_YAML = DATASET_ROOT / "data.yaml"
HARD_TEST_YAML = DATASET_ROOT / "data_hard_test.yaml"

MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
RESULTS_DIR = PROJECT_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
EVAL_METRICS_PATH = RESULTS_DIR / "eval_metrics.json"
SAMPLE_PRED_DIR = RESULTS_DIR / "sample_predictions"

DEFAULT_CONF = 0.35
DEFAULT_IMGSZ = 512

# Default lower-center road / crosswalk trapezoid in normalized [0, 1] image coords
# Order: top-left, top-right, bottom-right, bottom-left
DEFAULT_ROI_NORM = [
    (0.15, 0.55),
    (0.85, 0.55),
    (0.98, 0.98),
    (0.02, 0.98),
]
