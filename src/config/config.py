from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_RAW = ROOT_DIR / "data" / "raw"
DATA_INTERIM = ROOT_DIR / "data" / "interim"
DATA_PROCESSED = ROOT_DIR / "data" / "processed"

MODELS = ROOT_DIR / "models" 
MODELS_BASELINE = ROOT_DIR / "models" / "baseline"
MODELS_TUNED = ROOT_DIR / "models" / "tuned"
MODELS_METRICS = ROOT_DIR / "models" / "metrics"

RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGET_COLUMN = "RUL"

HEALTHY_THRESHOLD = 0.7
WARNING_THRESHOLD = 0.4

HI_FEATURES = ["s3_std", "s3_var", "s4_shape_factor"]