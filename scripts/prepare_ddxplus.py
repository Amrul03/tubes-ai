"""SehatRantau - siapkan DDXPlus (versi English) agar tidak redundan dan teraudit bias.

Pemakaian:
    python prepare_ddxplus.py <folder_ddxplus> <folder_output> [--min-age 15] [--cap 1500]

<folder_ddxplus> berisi file asli dari figshare (DDXPlus Dataset English):
    release_train_patients.zip, release_validate_patients.zip, release_test_patients.zip
    release_evidences.json, release_conditions.json
(.zip boleh tetap .zip - pandas membacanya langsung; .csv hasil ekstrak juga bisa.)
"""
import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, top_k_accuracy_score

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--min-age", type=int, default=15, help="populasi mahasiswa: buang pasien anak")
ap.add_argument("--cap", type=int, default=1500, help="maks baris unik per penyakit di train")
ap.add_argument("--min-class", type=int, default=300, help="penyakit dengan baris < ini dibuang")
ap.add_argument("--min-prev", type=float, default=0.001, help="fitur dengan prevalensi < ini dibuang")
args = ap.parse_args()
src, out = Path(args.src), Path(args.out)
out.mkdir(parents=True, exist_ok=True)
SEED = 42
log = {}


def load_split(name):
    for ext in (".zip", ".csv"):
        p = src / f"release_{name}_patients{ext}"
        if p.exists():
            return pd.read_csv(p)
    raise FileNotFoundError(f"release_{name}_patients(.zip|.csv) tidak ada di {src}")


conditions = json.loads((src / "release_conditions.json").read_text(encoding="utf-8"))
evidences = json.loads((src / "release_evidences.json").read_text(encoding="utf-8"))
severity = {k: v["severity"] for k, v in conditions.items()}

splits = {s: load_split(s) for s in ("train", "validate", "test")}
log["rows_raw"] = {s: int(len(d)) for s, d in splits.items()}

clean = {}
for s, d in splits.items():
    # 1. kolom yang bocor / redundan untuk fitur:
    #    DIFFERENTIAL_DIAGNOSIS = turunan dari label (kebocoran), INITIAL_EVIDENCE sudah ada di EVIDENCES
    d = d[["AGE", "SEX", "PATHOLOGY", "EVIDENCES"]].copy()
    # 2. populasi sasaran: mahasiswa (usia >= min_age)
    d = d[d["AGE"] >= args.min_age]
    # 3. normalisasi daftar gejala agar urutan tidak membuat "duplikat palsu"
    d["EVIDENCES"] = d["EVIDENCES"].apply(lambda x: "|".join(sorted(ast.literal_eval(x))))
    # 4. duplikat persis -> 1 baris + bobot (distribusi asli tetap terjaga)
    key = ["AGE", "SEX", "PATHOLOGY", "EVIDENCES"]
    g = d.groupby(key, as_index=False).size().rename(columns={"size": "bobot"})
    log.setdefault("duplicates_collapsed", {})[s] = int(len(d) - len(g))
    clean[s] = g

# 5. buang baris val/test yang identik dengan baris train (kebocoran antar-split)
train_keys = set(map(tuple, clean["train"][["AGE", "SEX", "PATHOLOGY", "EVIDENCES"]].values))
for s in ("validate", "test"):
    m = clean[s][["AGE", "SEX", "PATHOLOGY", "EVIDENCES"]].apply(tuple, axis=1).isin(train_keys)
    log.setdefault("leak_rows_removed", {})[s] = int(m.sum())
    clean[s] = clean[s][~m]

# 6. penyakit terlalu langka untuk populasi ini dibuang
counts = clean["train"]["PATHOLOGY"].value_counts()
keep = counts[counts >= args.min_class].index
log["pathologies_dropped"] = sorted(set(counts.index) - set(keep))
for s in clean:
    clean[s] = clean[s][clean[s]["PATHOLOGY"].isin(keep)]

# 7. batasi baris per penyakit di train agar seimbang & ringan (stratified)
tr = clean["train"]
tr = tr.sample(frac=1, random_state=SEED).groupby("PATHOLOGY").head(args.cap)
clean["train"] = tr.reset_index(drop=True)


# 8. multi-hot encoding gejala
def encode(df, vocab=None):
    tokens = df["EVIDENCES"].str.split("|")
    if vocab is None:
        prev = pd.Series([t for row in tokens for t in set(row)]).value_counts() / len(df)
        vocab = sorted(prev[prev >= args.min_prev].index)
    idx = {t: i for i, t in enumerate(vocab)}
    X = np.zeros((len(df), len(vocab)), dtype=np.uint8)
    for r, row in enumerate(tokens):
        for t in row:
            if t in idx:
                X[r, idx[t]] = 1
    X = pd.DataFrame(X, columns=vocab, index=df.index)
    X.insert(0, "SEX_M", (df["SEX"] == "M").astype(np.uint8))
    X.insert(0, "AGE", df["AGE"].values)
    return X, vocab


Xtr, vocab = encode(clean["train"])
log["features_after_rare_filter"] = len(vocab)
# 9. kolom identik (redundan sempurna) -> simpan satu
dup_cols = Xtr.T.duplicated()
redundant = list(Xtr.columns[dup_cols])
Xtr = Xtr.loc[:, ~dup_cols]
vocab = [v for v in vocab if v not in redundant]
log["identical_columns_removed"] = redundant
Xva, _ = encode(clean["validate"], vocab)
Xte, _ = encode(clean["test"], vocab)

for name, X, d in (("train", Xtr, clean["train"]), ("validate", Xva, clean["validate"]), ("test", Xte, clean["test"])):
    full = X.copy()
    full["bobot"] = d["bobot"].values
    full["PATHOLOGY"] = d["PATHOLOGY"].values
    full.to_csv(out / f"ddx_{name}.csv", index=False)
log["rows_final"] = {s: int(len(clean[s])) for s in clean}
log["n_pathologies"] = int(len(keep))

# 10. kamus fitur: kode -> pertanyaan bahasa Inggris (+ kolom terjemahan diisi tim)
rows = []
for col in vocab:
    base, _, val = col.partition("_@_")
    ev = evidences.get(base, {})
    meaning = ev.get("value_meaning", {}).get(val, {}).get("en", val) if val else ""
    rows.append({"kode": col, "pertanyaan_en": ev.get("question_en", ""), "nilai_en": meaning,
                 "antecedent": ev.get("is_antecedent", ""), "pertanyaan_id": ""})
pd.DataFrame(rows).to_csv(out / "kamus_fitur.csv", index=False)
pd.DataFrame([{"penyakit": k, "icd10": v.get("icd10-id"), "severity": v["severity"]}
              for k, v in conditions.items() if k in keep]).sort_values("severity").to_csv(
    out / "daftar_penyakit.csv", index=False)

# 11. audit bias: model baseline, akurasi per kelompok jenis kelamin & usia
clf = LogisticRegression(max_iter=2000, n_jobs=-1)
clf.fit(Xtr, clean["train"]["PATHOLOGY"], sample_weight=clean["train"]["bobot"])
proba = clf.predict_proba(Xte)
yte, wte = clean["test"]["PATHOLOGY"].values, clean["test"]["bobot"].values
pred = clf.classes_[proba.argmax(1)]
log["test_top1"] = round(float(accuracy_score(yte, pred, sample_weight=wte)), 4)
log["test_top3"] = round(float(top_k_accuracy_score(yte, proba, k=3, labels=clf.classes_, sample_weight=wte)), 4)

grp = pd.DataFrame({"sex": clean["test"]["SEX"].values, "age": clean["test"]["AGE"].values,
                    "y": yte, "pred": pred, "w": wte})
grp["age_group"] = pd.cut(grp["age"], [0, 24, 44, 200], labels=["15-24", "25-44", "45+"])
grp["top3"] = [y in clf.classes_[np.argsort(p)[-3:]] for y, p in zip(yte, proba)]


def by(col):
    res = {}
    for g, d in grp.groupby(col, observed=True):
        res[str(g)] = {"n": int(d["w"].sum()),
                       "top1": round(float(((d["y"] == d["pred"]) * d["w"]).sum() / d["w"].sum()), 4),
                       "top3": round(float((d["top3"] * d["w"]).sum() / d["w"].sum()), 4)}
    return res


log["fairness_sex"] = by("sex")
log["fairness_age_group"] = by("age_group")
gap = lambda r: round(max(v["top3"] for v in r.values()) - min(v["top3"] for v in r.values()), 4)
log["top3_gap_sex"], log["top3_gap_age"] = gap(log["fairness_sex"]), gap(log["fairness_age_group"])

(out / "laporan_ddxplus.json").write_text(json.dumps(log, indent=2, ensure_ascii=False))
print(json.dumps(log, indent=2, ensure_ascii=False))
