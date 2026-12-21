from pathlib import Path

# ── PATHS ──────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent

# Point this to the extracted Dog_Skin_Disease_Dataset_v1i folder
# which contains train/, valid/, test/ sub-directories.
DATA_DIR   = BASE_DIR / "data" / "Dog_Skin_Disease_Dataset"

TRAIN_DIR  = DATA_DIR / "train"
VALID_DIR  = DATA_DIR / "valid"
TEST_DIR   = DATA_DIR / "test"

OUTPUT_DIR = BASE_DIR / "outputs"
CKPT_DIR   = OUTPUT_DIR / "checkpoints"
LOG_DIR    = OUTPUT_DIR / "logs"
PLOT_DIR   = OUTPUT_DIR / "plots"
MODEL_PATH = CKPT_DIR  / "dog_skin_cnn_final"   # SavedModel (no extension)

for d in [OUTPUT_DIR, CKPT_DIR, LOG_DIR, PLOT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── IMAGE ──────────────────────────────────────────────────────────────────────
IMG_SIZE   = (224, 224)       # EfficientNetB3 native resolution
IMG_SHAPE  = (224, 224, 3)

# ── TRAINING ───────────────────────────────────────────────────────────────────
BATCH_SIZE  = 32
EPOCHS_P1   = 15   # Phase 1: frozen base — train head only
EPOCHS_P2   = 20   # Phase 2: fine-tune top EfficientNet layers
LR_P1       = 1e-3
LR_P2       = 5e-5
SEED        = 42
UNFREEZE_AT = 200  # Unfreeze EfficientNetB3 layers after this index

# ── CLASSES ────────────────────────────────────────────────────────────────────
# Matches the folder names in the dataset (alphabetical order = Keras order)
CLASS_NAMES = [
    "bacterial dermatosis",
    "fungal infection",
    "healthy",
    "hypersensitivity dermatitis",
]

NUM_CLASSES = len(CLASS_NAMES)   # 4

# ── DOG TREATMENT GUIDE ────────────────────────────────────────────────────────
TREATMENT = {
    "bacterial dermatosis": (
        "Consult a veterinarian promptly. Treatment typically involves a course of "
        "antibiotics (e.g. amoxicillin-clavulanate or cephalexin) prescribed by a vet. "
        "Medicated shampoos containing chlorhexidine or benzoyl peroxide may be recommended. "
        "Keep the area clean and dry; prevent the dog from licking or scratching."
    ),
    "fungal infection": (
        "Antifungal medications are the primary treatment — topical (miconazole or "
        "clotrimazole shampoo/cream) and/or systemic (fluconazole, itraconazole). "
        "Isolate the dog temporarily as ringworm is contagious to humans and other pets. "
        "Disinfect bedding and grooming tools. Vet consultation is essential."
    ),
    "healthy": (
        "No skin disease detected — your dog appears healthy! "
        "Continue regular grooming, a balanced diet rich in omega-3 fatty acids, "
        "routine flea/tick prevention, and annual vet check-ups to maintain skin health."
    ),
    "hypersensitivity dermatitis": (
        "Identify and remove the allergen trigger (food, pollen, dust mites, flea bites). "
        "Treatment may include antihistamines, corticosteroids (short-term), or newer "
        "biologics like oclacitinib (Apoquel) or lokivetmab (Cytopoint). "
        "Hypoallergenic diet trials, regular bathing with soothing oatmeal shampoo, "
        "and strict flea prevention are recommended. Always follow vet guidance."
    ),
}
