"""SehatRantau (Opsi B) - latih Condition Classifier dari kaggle_unik.csv (Guide §9 langkah 2B & 4).

Pemakaian:
    python scripts/train_classifier_kaggle.py [--folds 5]

- Evaluasi: StratifiedKFold pada baris UNIK saja (Testing.csv asli bocor, jadi tidak dipakai).
- Membandingkan LogisticRegression, MultinomialNB, RandomForest; model dengan top-3 CV terbaik disimpan.
- Output: models/classifier.joblib {"model","features","severity","oos_keywords","dataset"}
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import BernoulliNB

warnings.filterwarnings("ignore", message="The least populated class")
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--processed", default=str(ROOT / "data/processed"))
ap.add_argument("--folds", type=int, default=5)
args = ap.parse_args()
proc = Path(args.processed)

df = pd.read_csv(proc / "kaggle_unik.csv")
feats = [c for c in df.columns if c != "PATHOLOGY"]
X, y = df[feats], df["PATHOLOGY"].values
sev = pd.read_csv(proc / "daftar_penyakit.csv").set_index("penyakit")["severity"].to_dict()

kandidat = {
    "logreg": LogisticRegression(max_iter=3000, C=1.0),
    "bernoulli_nb": BernoulliNB(alpha=1.0),
    "random_forest": RandomForestClassifier(n_estimators=300, random_state=42),
}
cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
laporan = {"n_baris_unik": len(df), "n_fitur": len(feats), "n_penyakit": int(pd.Series(y).nunique()),
           "evaluasi": f"StratifiedKFold({args.folds}) pada baris unik", "model": {}}
terbaik = None
for nama, m in kandidat.items():
    proba = cross_val_predict(m, X, y, cv=cv, method="predict_proba")
    kelas = np.array(sorted(set(y)))
    urut = np.argsort(proba, axis=1)[:, ::-1]
    top1 = float(np.mean(kelas[urut[:, 0]] == y))
    top3 = float(np.mean([yy in kelas[u[:3]] for yy, u in zip(y, urut)]))
    pmax = proba.max(1)
    laporan["model"][nama] = {"top1": round(top1, 4), "top3": round(top3, 4),
                              "median_prob_tertinggi": round(float(np.median(pmax)), 3),
                              "pct_prob_tertinggi_lt_OOS_0.35": round(float(np.mean(pmax < 0.35)), 3)}
    print(nama, laporan["model"][nama])
    if terbaik is None or (top3, top1) > terbaik[1]:
        terbaik = (nama, (top3, top1))

laporan["dipilih"] = terbaik[0]
laporan["keadilan"] = "tidak bisa diaudit: dataset tanpa usia/jenis kelamin (tulis sebagai keterbatasan)"
model = kandidat[terbaik[0]].fit(X, y)

out = ROOT / "models/classifier.joblib"
out.parent.mkdir(parents=True, exist_ok=True)
# Kaggle sudah mencakup dengue/tifoid/malaria/gastroenteritis, jadi kata kunci "di luar cakupan" dikosongkan;
# out-of-scope hanya dari probabilitas rendah atau tidak ada gejala yang cocok.
joblib.dump({"model": model, "features": feats, "severity": sev, "oos_keywords": [], "dataset": "kaggle"}, out)
(ROOT / "outputs/eval").mkdir(parents=True, exist_ok=True)
(ROOT / "outputs/eval/model_eval.json").write_text(json.dumps(laporan, indent=2), encoding="utf-8")
print(f"\nModel '{terbaik[0]}' disimpan ke {out}; laporan di outputs/eval/model_eval.json")
