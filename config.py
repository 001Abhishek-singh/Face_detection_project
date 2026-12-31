"""Saare paths aur settings ek jagah. Paths pathlib se bane hain, isliye
Windows / Mac / Linux sab par chalte hain (original notebook mein '\\' wale
Windows-only paths the)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
ANC_DIR = DATA_DIR / "anchor"      # tumhari face photos (reference)
POS_DIR = DATA_DIR / "positive"    # tumhari face photos (same person)
NEG_DIR = DATA_DIR / "negative"    # dusre logon ki photos (LFW dataset)

APP_DIR = ROOT / "application_data"
INPUT_IMG_DIR = APP_DIR / "input_image"
INPUT_IMG_PATH = INPUT_IMG_DIR / "input_image.jpg"
VERIF_DIR = APP_DIR / "verification_images"

MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "siamese_model.keras"
HISTORY_PLOT = MODELS_DIR / "training_history.png"

IMG_SIZE = 100       # model input: 100x100
CROP_SIZE = 250      # webcam se 250x250 center crop

LFW_URL = "http://vis-www.cs.umass.edu/lfw/lfw.tgz"
IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def make_dirs():
    for d in (ANC_DIR, POS_DIR, NEG_DIR, INPUT_IMG_DIR, VERIF_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)   # exist_ok => dobara run karne par error nahi


def list_images(folder):
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("."))
