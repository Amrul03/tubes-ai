"""SehatRantau (Opsi B) - siapkan Kaggle "Disease Symptom Prediction" (itachi9604) tanpa redundansi.

Pemakaian:
    python scripts/prepare_kaggle.py data/raw/kaggle data/processed

<folder_kaggle> boleh berisi salah satu (atau keduanya) format berikut:
  a) dataset.csv            -> kolom Disease, Symptom_1..Symptom_17   (versi Kaggle)
  b) Training.csv           -> one-hot 132 gejala + kolom prognosis    (versi GitHub healthcare-chatbot)
     Testing.csv (opsional) -> hanya dipakai untuk MEMBUKTIKAN kebocoran; tidak dipakai evaluasi.

Langkah (Guide §3.3 & §9 langkah 2B):
  1. normalisasi nama gejala & penyakit (spasi, underscore ganda, spasi di ujung)
  2. one-hot gejala, lalu drop_duplicates (4.920 -> ~304 baris unik)
  3. cek berapa baris Testing.csv identik dengan training (kebocoran)
  4. tulis kaggle_unik.csv, kamus_fitur.csv (untuk Intake Agent), daftar_penyakit.csv (+ severity),
     laporan_kaggle.json
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
log = {}


def norm_gejala(s: str) -> str:
    s = re.sub(r"\.\d+$", "", str(s).strip())  # pandas menamai kolom kembar "x.1" (mis. fluid_overload)
    s = re.sub(r"[\s_]+", "_", s.lower())
    return s.strip("_")


def norm_penyakit(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip())


def kunci_penyakit(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def dari_dataset_csv(p: Path) -> pd.DataFrame:
    d = pd.read_csv(p)
    sym_cols = [c for c in d.columns if c.lower().startswith("symptom")]
    rows = []
    for _, r in d.iterrows():
        gej = {norm_gejala(v) for v in r[sym_cols] if pd.notna(v) and str(v).strip()}
        rows.append({"PATHOLOGY": norm_penyakit(r["Disease"]), **{g: 1 for g in gej}})
    return pd.DataFrame(rows).fillna(0)


def dari_onehot_csv(p: Path) -> pd.DataFrame:
    d = pd.read_csv(p)
    d = d.loc[:, ~d.columns.str.startswith("Unnamed")]
    d = d.rename(columns={"prognosis": "PATHOLOGY"})
    d["PATHOLOGY"] = d["PATHOLOGY"].map(norm_penyakit)
    d.columns = ["PATHOLOGY" if c == "PATHOLOGY" else norm_gejala(c) for c in d.columns]
    return d.T.groupby(level=0).max().T  # kolom yang jadi kembar setelah normalisasi digabung


if (src / "dataset.csv").exists():
    df = dari_dataset_csv(src / "dataset.csv")
    log["sumber"] = "dataset.csv (Kaggle)"
elif (src / "Training.csv").exists():
    df = dari_onehot_csv(src / "Training.csv")
    log["sumber"] = "Training.csv (one-hot)"
else:
    raise SystemExit(f"Tidak ada dataset.csv atau Training.csv di {src}")

fitur = sorted(c for c in df.columns if c != "PATHOLOGY")
df = df[fitur + ["PATHOLOGY"]]
df[fitur] = df[fitur].astype("uint8")
log["baris_mentah"] = int(len(df))

# 1. buang duplikat persis (sumber utama redundansi dataset ini)
unik = df.drop_duplicates().reset_index(drop=True)
log["baris_unik"] = int(len(unik))
log["duplikat_dibuang"] = int(len(df) - len(unik))
log["pct_duplikat"] = round(100 * (len(df) - len(unik)) / len(df), 1)

# 2. baris dengan gejala identik tapi label berbeda (ambigu) -> dilaporkan
g = unik.groupby(fitur)["PATHOLOGY"].nunique()
log["pola_gejala_berlabel_ganda"] = int((g > 1).sum())

# 3. gejala yang tidak pernah muncul setelah dedup -> buang
kosong = [c for c in fitur if unik[c].sum() == 0]
unik = unik.drop(columns=kosong)
fitur = [c for c in fitur if c not in kosong]
log["fitur_kosong_dibuang"] = kosong
log["n_fitur"] = len(fitur)

# 4. bukti kebocoran: Testing.csv vs training
if (src / "Testing.csv").exists():
    te = dari_onehot_csv(src / "Testing.csv")
    te = te.reindex(columns=fitur + ["PATHOLOGY"], fill_value=0)
    kunci_tr = set(map(tuple, unik[fitur + ["PATHOLOGY"]].values.tolist()))
    bocor = sum(tuple(r) in kunci_tr for r in te[fitur + ["PATHOLOGY"]].values.tolist())
    log["testing_identik_dengan_training"] = f"{bocor}/{len(te)} (Testing.csv TIDAK dipakai untuk evaluasi)"

per = unik["PATHOLOGY"].value_counts()
log["n_penyakit"] = int(per.size)
log["baris_unik_per_penyakit"] = {"min": int(per.min()), "median": float(per.median()), "max": int(per.max())}
log["penyakit_lt5_baris"] = per[per < 5].to_dict()

unik.to_csv(out / "kaggle_unik.csv", index=False)

# 5. kamus fitur untuk Intake Agent (format sama dengan kamus DDXPlus)
pd.DataFrame([{"kode": f, "pertanyaan_en": f.replace("_", " "), "nilai_en": "", "antecedent": "",
               "pertanyaan_id": ""} for f in fitur]).to_csv(out / "kamus_fitur.csv", index=False)

# 6. severity per penyakit dari config/severity_penyakit_kaggle.csv (dataset Kaggle tidak punya)
sev_path = ROOT / "config/severity_penyakit_kaggle.csv"
sev = pd.read_csv(sev_path)
sev_map = {kunci_penyakit(p): int(s) for p, s in zip(sev["penyakit"], sev["severity"])}
daftar = pd.DataFrame({"penyakit": sorted(per.index)})
daftar["severity"] = daftar["penyakit"].map(lambda p: sev_map.get(kunci_penyakit(p)))
tanpa = daftar[daftar["severity"].isna()]["penyakit"].tolist()
log["penyakit_tanpa_severity"] = tanpa
if tanpa:
    print(f"PERINGATAN: belum ada severity untuk {tanpa} -> tambahkan di {sev_path.name}; sementara diisi 3")
daftar["severity"] = daftar["severity"].fillna(3).astype(int)
daftar.sort_values(["severity", "penyakit"]).to_csv(out / "daftar_penyakit.csv", index=False)

log["catatan_bias"] = ("Asal-usul data tidak dijelaskan pembuatnya; tanpa usia/jenis kelamin sehingga keadilan antar-"
                       "kelompok TIDAK bisa diaudit; jumlah baris per penyakit dibuat seragam (artifisial), bukan "
                       "prevalensi nyata.")
(out / "laporan_kaggle.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(log, indent=2, ensure_ascii=False))
