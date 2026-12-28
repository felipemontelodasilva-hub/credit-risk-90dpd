"""Central configuration constants for the 90+ DPD credit risk modeling pipeline."""

from pathlib import Path

# Reproducibility & dataset sizing
RANDOM_SEED: int = 42
N_SAMPLES: int = 2_000
TEST_SIZE: float = 0.20
ALPHA: float = 0.05
DECISION_THRESHOLD: float = 0.25

# Paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
OUTPUT_DIR: Path = PROJECT_ROOT / "outputs"
FULL_DATASET_CSV: Path = DATA_DIR / "credit_risk_synthetic_2000.csv"
TRAIN_DATASET_CSV: Path = DATA_DIR / "train_dataset.csv"
TEST_DATASET_CSV: Path = DATA_DIR / "test_dataset.csv"
MOCK_PREDICTIONS_CSV: Path = DATA_DIR / "mock_borrowers_predictions.csv"
EDA_PLOT_PATH: Path = OUTPUT_DIR / "eda_risk_factors.png"
EVAL_PLOT_PATH: Path = OUTPUT_DIR / "model_evaluation.png"

# Feature schema
NUM_COLS: list[str] = [
    "credit_score",
    "monthly_income",
    "loan_amount",
    "debt_to_income_ratio",
    "num_previous_late_payments",
    "loan_term_months",
]

CAT_COLS: list[str] = [
    "employment_status",
    "loan_purpose",
    "housing_status",
]

TARGET_COL: str = "default_90d"

# Explicit category ordering so OneHotEncoder(drop="first") drops intuitive baselines:
#   employment_status baseline -> "employed"
#   loan_purpose baseline      -> "auto"
#   housing_status baseline    -> "mortgage"
CAT_CATEGORIES: list[list[str]] = [
    ["employed", "self-employed", "unemployed"],
    ["auto", "debt_consolidation", "education", "home_improvement"],
    ["mortgage", "own", "rent"],
]

BASELINE_CATEGORIES: dict[str, str] = {
    col: cats[0] for col, cats in zip(CAT_COLS, CAT_CATEGORIES)
}
