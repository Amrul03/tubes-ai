"""SehatRantau (Opsi B) - latih Condition Classifier dari kaggle_unik.csv (Guide §9 langkah 2B & 4).

Pemakaian:
    python scripts/train_classifier_kaggle.py [--folds 5] [--augment 30]

Masalah: tiap baris Kaggle memuat rata-rata ~7-8 gejala, padahal pengguna biasanya hanya menyebut 3-5.
Model yang dilatih dari baris lengkap jadi ragu/aneh saat menerima keluhan parsial.

Solusi: augmentasi "keluhan parsial" HANYA pada data latih tiap fold: dari setiap baris unik diambil
subset acak gejalanya (ukuran 2..semua). Baris uji tidak pernah ikut diaugmentasi.

Evaluasi StratifiedKFold pada 304 baris UNIK (Testing.csv asli bocor, tidak dipakai):
  - "lengkap": baris uji apa adanya
  - "parsial_3": tiap baris uji disampel 3 gejala acak (5x) -> mendekati keluhan nyata pengguna
Dilaporkan juga tabel ambang OOS: cakupan vs akurasi top-1 untuk beberapa ambang probabilitas,
sebagai dasar menetapkan OOS_THRESHOLD (Guide §5.3).

Output: models/classifier.joblib {"model","features","severity","oos_keywords","dataset"}
        outputs/eval/model_eval.json
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")
import argparse
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import BernoulliNB

warnings.filterwarnings("ignore", message="The least populated class")
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--processed", default=str(ROOT / "data/processed"))
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--augment", type=int, default=30, help="jumlah subset acak per baris unik (data latih saja)")
args = ap.parse_args()
proc = Path(args.processed)
SEED = 42

df = pd.read_csv(proc / "kaggle_unik.csv")
feats = [c for c in df.columns if c != "PATHOLOGY"]
X, y = df[feats].values.astype(np.uint8), df["PATHOLOGY"].values
sev = pd.read_csv(proc / "daftar_penyakit.csv").set_index("penyakit")["severity"].to_dict()


def augment(X, y, n, rng):
    rows, labels = [X], [y]
    for xi, yi in zip(X, y):
        idx = np.flatnonzero(xi)
        k = len(idx)
        for _ in range(n):
            r = rng.integers(min(2, k), k + 1)
            sub = np.zeros_like(xi)
            sub[rng.choice(idx, size=r, replace=False)] = 1
            rows.append(sub[None, :])
            labels.append(np.array([yi]))
    Xa, ya = np.vstack(rows), np.concatenate(labels)
    uniq = pd.DataFrame(Xa).assign(_y=ya).drop_duplicates()
    return uniq.drop(columns="_y").values, uniq["_y"].values


def parsial(X, y, ukuran, ulang, rng):
    rows, labels = [], []
    for xi, yi in zip(X, y):
        idx = np.flatnonzero(xi)
        for _ in range(ulang):
            sub = np.zeros_like(xi)
            sub[rng.choice(idx, size=min(ukuran, len(idx)), replace=False)] = 1
            rows.append(sub)
            labels.append(yi)
    return np.array(rows), np.array(labels)


def metrik(model, X, y):
    proba = model.predict_proba(X)
    urut = np.argsort(proba, axis=1)[:, ::-1]
    benar1 = model.classes_[urut[:, 0]] == y
    top3 = np.array([yy in model.classes_[u[:3]] for yy, u in zip(y, urut)])
    return benar1, top3, proba.max(1)


kandidat = {
    "logreg": LogisticRegression(max_iter=3000, C=1.0),
    "bernoulli_nb": BernoulliNB(alpha=0.5),
    "random_forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
}
cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
laporan = {"n_baris_unik": len(df), "n_fitur": len(feats), "n_penyakit": int(pd.Series(y).nunique()),
           "rata2_gejala_per_baris": round(float(X.sum(1).mean()), 1),
           "evaluasi": f"StratifiedKFold({args.folds}) pada baris unik; augmentasi parsial x{args.augment} "
                       f"hanya pada data latih tiap fold", "model": {}}
terbaik = None
for nama, base in kandidat.items():
    rng = np.random.default_rng(SEED)
    hasil = {"lengkap": [[], [], []], "parsial_3": [[], [], []]}
    for tr, te in cv.split(X, y):
        Xa, ya = augment(X[tr], y[tr], args.augment, rng)
        m = clone(base).fit(Xa, ya)
        for kunci, (Xe, ye) in {"lengkap": (X[te], y[te]),
                                "parsial_3": parsial(X[te], y[te], 3, 5, rng)}.items():
            for i, v in enumerate(metrik(m, Xe, ye)):
                hasil[kunci][i].append(v)
    rep = {}
    for kunci, (b1, t3, pm) in hasil.items():
        b1, t3, pm = np.concatenate(b1), np.concatenate(t3), np.concatenate(pm)
        rep[kunci] = {"top1": round(float(b1.mean()), 4), "top3": round(float(t3.mean()), 4),
                      "median_prob_tertinggi": round(float(np.median(pm)), 3)}
        if kunci == "parsial_3":
            rep["ambang_oos_parsial_3"] = {
                str(t): {"cakupan": round(float((pm >= t).mean()), 3),
                         "top1_saat_ditampilkan": round(float(b1[pm >= t].mean()), 3) if (pm >= t).any() else None}
                for t in (0.15, 0.2, 0.25, 0.3, 0.35, 0.5)}
    laporan["model"][nama] = rep
    print(nama, json.dumps(rep, indent=1))
    skor = (rep["parsial_3"]["top1"], rep["parsial_3"]["top3"])
    if terbaik is None or skor > terbaik[1]:
        terbaik = (nama, skor)

laporan["dipilih"] = terbaik[0]
laporan["kriteria_pemilihan"] = ("top-1 lalu top-3 pada skenario parsial_3; probabilitas terkalibrasi penting untuk "
                                 "ambang OOS (Naive Bayes cenderung terlalu yakin)")
laporan["keadilan"] = "tidak bisa diaudit: dataset tanpa usia/jenis kelamin (tulis sebagai keterbatasan)"
Xa, ya = augment(X, y, args.augment, np.random.default_rng(SEED))
laporan["n_baris_latih_final_setelah_augmentasi"] = int(len(ya))
model = clone(kandidat[terbaik[0]]).fit(pd.DataFrame(Xa, columns=feats), ya)

out = ROOT / "models/classifier.joblib"
out.parent.mkdir(parents=True, exist_ok=True)
# Kaggle sudah mencakup dengue/tifoid/malaria/gastroenteritis, jadi kata kunci "di luar cakupan" dikosongkan;
# out-of-scope hanya dari probabilitas rendah atau tidak ada gejala yang cocok.
joblib.dump({"model": model, "features": feats, "severity": sev, "oos_keywords": [], "dataset": "kaggle"}, out)
(ROOT / "outputs/eval").mkdir(parents=True, exist_ok=True)
(ROOT / "outputs/eval/model_eval.json").write_text(json.dumps(laporan, indent=2), encoding="utf-8")
print(f"\nModel '{terbaik[0]}' disimpan ke {out}; laporan di outputs/eval/model_eval.json")
