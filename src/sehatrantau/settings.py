"""Path proyek dan parameter dari .env (Guide §7.3)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
DOCS_DIR = DATA_DIR / "docs"
MODELS_DIR = ROOT / "models"
VECTORSTORE_DIR = ROOT / "vectorstore"
OUTPUTS_DIR = ROOT / "outputs"

CLASSIFIER_PATH = MODELS_DIR / "classifier.joblib"
RED_FLAGS_PATH = CONFIG_DIR / "red_flags.yaml"
OTC_WHITELIST_PATH = CONFIG_DIR / "otc_whitelist.csv"
KAMUS_GEJALA_PATH = CONFIG_DIR / "kamus_gejala_id.csv"
KAMUS_FITUR_PATH = PROCESSED_DIR / "kamus_fitur.csv"
RINGKASAN_ULASAN_PATH = PROCESSED_DIR / "ringkasan_ulasan_otc.csv"

OOS_THRESHOLD = float(os.getenv("OOS_THRESHOLD", 0.35))
SERIOUS_PROB = float(os.getenv("SERIOUS_PROB", 0.15))
SELFCARE_MAX_DAYS = float(os.getenv("SELFCARE_MAX_DAYS", 3))
MAX_REVISION = int(os.getenv("MAX_REVISION", 2))
MAX_FOLLOWUP = int(os.getenv("MAX_FOLLOWUP", 2))

DISCLAIMER = (
    "Ini BUKAN diagnosis dan bukan resep. SehatRantau hanya memberi indikasi awal dan informasi rujukan, "
    "tidak menggantikan dokter, apoteker, atau tenaga kesehatan. "
    "Bila keluhan memburuk, segera ke Puskesmas/klinik kampus atau hubungi 119."
)
