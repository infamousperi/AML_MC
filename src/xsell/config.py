from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

ROLLUP_MONTHS = 12
LAG_MONTHS = 1
MIN_AGE_YEARS = 18
TARGET_CARD_TYPES = ("classic", "gold")
EXCLUDED_CARD_TYPES = ("junior",)

SCORING_MONTH = "1999-01"
VALIDATION_SHARE = 0.2
TEST_SHARE = 0.2
RANDOM_STATE = 1312
