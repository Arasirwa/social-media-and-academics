"""Project-wide constants: paths, column groups and plotting palette.

Keeping these in one place means every notebook and script agrees on
what a "numeric feature" is, where the raw data lives, and which colours
represent which group.
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "students_social_media_addiction.csv"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DATA_PATH = PROCESSED_DIR / "students_clean.csv"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42
ALPHA = 0.05  # significance level for all hypothesis tests

# --------------------------------------------------------------------------- #
# Columns
# --------------------------------------------------------------------------- #
ID_COL = "student_id"
TARGET_RAW = "affects_academic_performance"
TARGET = "academic_impact"  # binary 1 = Yes, 0 = No

NUMERIC_COLS = [
    "age",
    "avg_daily_usage_hours",
    "sleep_hours_per_night",
    "mental_health_score",
    "conflicts_over_social_media",
    "addicted_score",
]

CATEGORICAL_COLS = [
    "gender",
    "academic_level",
    "country",
    "most_used_platform",
    "affects_academic_performance",
    "relationship_status",
]

# Ordered categories (used for plotting order and ordinal encodings)
ACADEMIC_LEVEL_ORDER = ["High School", "Undergraduate", "Graduate"]
AGE_GROUP_ORDER = ["18-19", "20-21", "22-24"]
USAGE_BIN_ORDER = ["<3 hrs", "3-4.9 hrs", "5-6.9 hrs", "7+ hrs"]
SLEEP_BIN_ORDER = ["<6 hrs", "6-6.9 hrs", "7-7.9 hrs", "8+ hrs"]
ADDICTION_LEVEL_ORDER = ["Low (2-4)", "Moderate (5-6)", "High (7-9)"]

# Platforms with fewer users than this are grouped into "Other" for
# modelling and chi-square tests (keeps expected cell counts >= 5).
MIN_PLATFORM_COUNT = 20

# --------------------------------------------------------------------------- #
# Modelling feature sets
# --------------------------------------------------------------------------- #
# Rare platforms are grouped inside the model pipeline by OneHotEncoder
# (min_frequency), so models take the raw `most_used_platform` column and
# a fitted model can score new data without any manual grouping.
# The self-reported target is almost a deterministic function of
# `addicted_score` (see notebook 04). We therefore compare three feature
# sets of decreasing "closeness" to the target, so the reader can see how
# much predictive power is genuine versus restating the addiction scale.
FEATURE_SETS = {
    # Everything except identifiers / country (110 levels, too sparse)
    "full": {
        "numeric": [
            "age",
            "avg_daily_usage_hours",
            "sleep_hours_per_night",
            "mental_health_score",
            "conflicts_over_social_media",
            "addicted_score",
        ],
        "categorical": [
            "gender",
            "academic_level",
            "relationship_status",
            "most_used_platform",
        ],
    },
    # Drop the addiction construct (score + conflicts, which is one of its
    # items). Keeps self-reported wellbeing.
    "no_addiction": {
        "numeric": [
            "age",
            "avg_daily_usage_hours",
            "sleep_hours_per_night",
            "mental_health_score",
        ],
        "categorical": [
            "gender",
            "academic_level",
            "relationship_status",
            "most_used_platform",
        ],
    },
    # Only objectively measurable behaviour + demographics: what a
    # university could realistically collect without a psych survey.
    "behavioural": {
        "numeric": ["age", "avg_daily_usage_hours", "sleep_hours_per_night"],
        "categorical": [
            "gender",
            "academic_level",
            "relationship_status",
            "most_used_platform",
        ],
    },
}

# Features used to segment students (unsupervised)
CLUSTER_NUMERIC = [
    "avg_daily_usage_hours",
    "sleep_hours_per_night",
    "mental_health_score",
    "addicted_score",
    "conflicts_over_social_media",
]

# --------------------------------------------------------------------------- #
# Plotting palette
# --------------------------------------------------------------------------- #
PRIMARY = "#6A5ACD"
SECONDARY = "#FFA07A"
ACCENT = "#2E8B57"
NEUTRAL = "#8C8C8C"

BINARY_PALETTE = {"No": "#00B894", "Yes": "#FF6B6B", 0: "#00B894", 1: "#FF6B6B"}
GENDER_PALETTE = {"Female": SECONDARY, "Male": PRIMARY}
