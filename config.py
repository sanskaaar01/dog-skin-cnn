
from pathlib import Path

# PATHS
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "Dog_Skin_Disease_6Class"

TRAIN_DIR = DATA_DIR / "train"
VALID_DIR = DATA_DIR / "valid"
TEST_DIR = DATA_DIR / "test"

OUTPUT_DIR = BASE_DIR / "outputs"
CKPT_DIR = OUTPUT_DIR / "checkpoints"
LOG_DIR = OUTPUT_DIR / "logs"
PLOT_DIR = OUTPUT_DIR / "plots"

MODEL_PATH = CKPT_DIR / "dog_skin_cnn_6class"

for directory in [OUTPUT_DIR, CKPT_DIR, LOG_DIR, PLOT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# IMAGE
IMG_SIZE = (224, 224)
IMG_SHAPE = (224, 224, 3)


# TRAINING
BATCH_SIZE = 32

EPOCHS_P1 = 15
EPOCHS_P2 = 20

LR_P1 = 1e-3
LR_P2 = 5e-5

SEED = 42
UNFREEZE_AT = 200


# CLASSES
CLASS_NAMES = [
    "Demodicosis",
    "Dermatitis",
    "Fungal Infections",
    "Healthy",
    "Hypersensitivity",
    "Ringworm",
]

NUM_CLASSES = len(CLASS_NAMES)


# DISPLAY DESCRIPTIONS
TREATMENT = {
    "Demodicosis": (
        "Possible demodectic mange. Veterinary examination and skin testing "
        "are needed to confirm the condition."
    ),
    "Dermatitis": (
        "Possible skin inflammation. A veterinarian should identify the "
        "underlying cause before treatment."
    ),
    "Fungal Infections": (
        "Possible fungal skin infection. Veterinary examination is needed "
        "to identify the organism and appropriate treatment."
    ),
    "Healthy": (
        "The image was classified as healthy. Continue routine grooming "
        "and veterinary check-ups."
    ),
    "Hypersensitivity": (
        "Possible allergic skin reaction. Consult a veterinarian to identify "
        "the trigger and discuss appropriate treatment."
    ),
    "Ringworm": (
        "Possible ringworm infection. Veterinary confirmation is important. "
        "Ringworm can spread to humans and other animals."
    ),
}
