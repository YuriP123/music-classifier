from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RNG = 42
N_JOBS = -1
DATA_TAG = "medium"
DATA_DIR     = PROJECT_ROOT / "data"
AUDIO_DIR    = DATA_DIR / "fma_medium"
METADATA_DIR = DATA_DIR / "fma_metadata"
MODELS_DIR = PROJECT_ROOT / "outputs/models"
OUTPUTS_DIR  = PROJECT_ROOT / "outputs"
CV_SUMMARY_CSV = OUTPUTS_DIR / "cv_summary.csv"
TEST_SUMMARY_CSV = OUTPUTS_DIR / "test_summary.csv"
SELECTED_FEATURES_CSV = OUTPUTS_DIR / "selected_features_top10.csv"
X_PATH       = OUTPUTS_DIR / f"X_{DATA_TAG}.npy"
IDS_PATH      = OUTPUTS_DIR / f"track_ids_{DATA_TAG}.npy"
BAD_FILES_CSV = OUTPUTS_DIR / f"bad_files_{DATA_TAG}.csv"
DATASET_CSV   = OUTPUTS_DIR / f"features_with_genre_{DATA_TAG}.csv"
EDM_DATASET = OUTPUTS_DIR / "edm_multilabel_set.csv"
EDM_LABEL_MANIFEST = OUTPUTS_DIR / "edm_manifest.csv"
# Librosa params
SR          = 22050
DURATION    = 30.0
N_FFT       = 2048
HOP_LENGTH  = 512
N_MFCC      = 20
SAVE_EVERY  = 500
# Modeling params
TEST_SIZE = 0.2
KNN_K     = 5
KBEST_K   = 10
CV_FOLDS  = 5
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
