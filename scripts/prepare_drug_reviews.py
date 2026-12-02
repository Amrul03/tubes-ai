"""SehatRantau - bersihkan UCI Drug Review (Drugs.com) dan ringkas khusus obat bebas (OTC).

Pemakaian:
    python prepare_drug_reviews.py <folder_uci_462> <otc_whitelist.csv> <folder_output>

<folder_uci_462> berisi drugsComTrain_raw.tsv dan drugsComTest_raw.tsv (unduh dari UCI ID 462).
<otc_whitelist.csv> daftar zat aktif yang BOLEH disebut sistem (kolom wajib: zat_aktif, nama_en).
Output dipakai agen obat sebagai "catatan pengalaman pengguna", BUKAN dasar dosis.
"""
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd

src, wl_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
log = {}

df = pd.concat([pd.read_csv(src / f, sep="\t") for f in ("drugsComTrain_raw.tsv", "drugsComTest_raw.tsv")],
               ignore_index=True)
df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
log["rows_raw"] = int(len(df))

# 1. rapikan teks (entitas HTML seperti &#039;)
df["review"] = df["review"].astype(str).map(html.unescape).str.strip().str.strip('"')
df["condition"] = df["condition"].astype(str).map(html.unescape).str.strip()

# 2. kolom condition yang rusak saat scraping (berisi potongan HTML) atau kosong
bad = df["condition"].str.contains("</span>", regex=False) | df["condition"].isin(["nan", ""])
log["rows_bad_condition"] = int(bad.sum())
df = df[~bad]

# 3. duplikat: ulasan yang sama tercatat di nama merek DAN nama generik -> satu baris
key = ["review", "condition", "rating", "date"]
names = df.groupby(key)["drugName"].agg(lambda s: "; ".join(sorted(set(s)))).rename("drug_names")
df = df.drop_duplicates(subset=key).merge(names, on=key)
log["rows_after_dedup"] = int(len(df))

# 4. hanya obat yang ada di whitelist OTC (pencocokan nama generik, tidak peka huruf besar)
wl = pd.read_csv(wl_path)
hits = []
for _, w in wl.iterrows():
    pat = re.compile(rf"\b{re.escape(str(w['nama_en']).lower())}\b")
    m = df[df["drug_names"].str.lower().str.contains(pat)].copy()
    m["zat_aktif"] = w["zat_aktif"]
    hits.append(m)
otc = pd.concat(hits, ignore_index=True) if hits else df.iloc[0:0]
log["rows_otc"] = int(len(otc))

# 5. ringkasan per zat aktif x kondisi (min. 20 ulasan agar tidak menyesatkan)
SIDE = ["nausea", "drows", "sleepy", "dizz", "stomach", "rash", "headache", "vomit", "itch"]
otc["sebut_efek_samping"] = otc["review"].str.lower().str.contains("|".join(SIDE))
summ = (otc.groupby(["zat_aktif", "condition"])
           .agg(n_ulasan=("review", "size"), rating_rata2=("rating", "mean"),
                pct_sebut_efek_samping=("sebut_efek_samping", "mean"))
           .reset_index())
summ = summ[summ["n_ulasan"] >= 20].round({"rating_rata2": 2, "pct_sebut_efek_samping": 3})
summ.sort_values(["zat_aktif", "n_ulasan"], ascending=[True, False]).to_csv(out / "ringkasan_ulasan_otc.csv", index=False)
otc.to_csv(out / "ulasan_otc_bersih.csv", index=False)

# 6. catatan bias yang wajib dilaporkan
log["catatan_bias"] = ("Ulasan sukarela dari pengguna Drugs.com (mayoritas AS); pengulas cenderung yang "
                       "sangat puas/tidak puas; tanpa data usia/jenis kelamin; rating bukan ukuran khasiat klinis.")
log["rating_distribution_otc"] = otc["rating"].value_counts().sort_index().to_dict()
(out / "laporan_drug_reviews.json").write_text(json.dumps(log, indent=2, ensure_ascii=False, default=int))
print(json.dumps(log, indent=2, ensure_ascii=False, default=int))
