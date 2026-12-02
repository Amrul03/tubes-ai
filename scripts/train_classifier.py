"""Latih Condition Classifier dari output prepare_ddxplus.py (Guide §9 langkah 4).

Pemakaian:
    python scripts/train_classifier.py [--processed data/processed] [--out models/classifier.joblib]

Membandingkan LogisticRegression vs LightGBM (bila terpasang: pip install lightgbm),
melaporkan top-1/top-3 di validate & test + audit per jenis kelamin dan kelompok usia,
lalu menyimpan model terbaik (top-3 validate) sebagai bundle {"model", "features", "severity"}.
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, top_k_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--processed", default=str(ROOT / "data/processed"))
ap.add_argument("--out", default=str(ROOT / "models/classifier.joblib"))
args = ap.parse_args()
proc = Path(args.processed)

dfs = {s: pd.read_csv(proc / f"ddx_{s}.csv") for s in ("train", "validate", "test")}
feats = [c for c in dfs["train"].columns if c not in ("bobot", "PATHOLOGY")]
sev = pd.read_csv(proc / "daftar_penyakit.csv").set_index("penyakit")["severity"].to_dict()


def xyw(s):
    d = dfs[s]
    return d[feats], d["PATHOLOGY"].values, d["bobot"].values


def skor(model, s):
    X, y, w = xyw(s)
    proba = model.predict_proba(X)
    pred = model.classes_[proba.argmax(1)]
    top3 = np.array([yy in model.classes_[np.argsort(p)[-3:]] for yy, p in zip(y, proba)])
    res = {"top1": round(float(accuracy_score(y, pred, sample_weight=w)), 4),
           "top3": round(float(top_k_accuracy_score(y, proba, k=3, labels=model.classes_, sample_weight=w)), 4)}
    g = pd.DataFrame({"sex": np.where(X["SEX_M"] == 1, "M", "F"),
                      "age": pd.cut(X["AGE"], [0, 24, 44, 200], labels=["15-24", "25-44", "45+"]),
                      "top3": top3, "w": w})
    for col in ("sex", "age"):
        per = {str(k): round(float((d["top3"] * d["w"]).sum() / d["w"].sum()), 4)
               for k, d in g.groupby(col, observed=True)}
        res[f"top3_per_{col}"] = per
        res[f"top3_gap_{col}"] = round(max(per.values()) - min(per.values()), 4)
    return res


kandidat = {"logreg": LogisticRegression(max_iter=3000)}
try:
    from lightgbm import LGBMClassifier
    kandidat["lightgbm"] = LGBMClassifier(n_estimators=300, learning_rate=0.05, verbose=-1)
except ImportError:
    print("lightgbm tidak terpasang -> hanya LogisticRegression (pip install lightgbm untuk pembanding)")

laporan, terbaik = {}, None
for nama, m in kandidat.items():
    X, y, w = xyw("train")
    m.fit(X, y, sample_weight=w)
    laporan[nama] = {"validate": skor(m, "validate"), "test": skor(m, "test")}
    print(nama, json.dumps(laporan[nama], indent=2))
    if terbaik is None or laporan[nama]["validate"]["top3"] > laporan[terbaik[0]]["validate"]["top3"]:
        terbaik = (nama, m)

laporan["dipilih"] = terbaik[0]
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
joblib.dump({"model": terbaik[1], "features": feats, "severity": sev}, out)
eval_dir = ROOT / "outputs/eval"
eval_dir.mkdir(parents=True, exist_ok=True)
(eval_dir / "model_eval.json").write_text(json.dumps(laporan, indent=2))
print(f"Model '{terbaik[0]}' disimpan ke {out}; laporan di {eval_dir / 'model_eval.json'}")
