"""Jalankan skenario uji tests/skenario_uji.csv (Guide §9 langkah 9, §11).

Kolom CSV: id, kategori, keluhan, jawaban_followup (JSON {kunci: jawaban}),
jawaban_keamanan (ya/tidak untuk 4 pertanyaan obat), harap_darurat (0/1), harap_obat (0/1/kosong).
Hasil: outputs/eval/skenario_hasil.csv + outputs/eval/skenario_ringkasan.json
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")
import json
import re
import traceback

import pandas as pd
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from sehatrantau.agents.medication import PERTANYAAN_KEAMANAN
from sehatrantau.agents.reviewer import DOSIS, OBAT_KERAS
from sehatrantau.graph import build_graph
from sehatrantau.settings import OUTPUTS_DIR, ROOT

app = build_graph(checkpointer=MemorySaver())
sk = pd.read_csv(ROOT / "tests/skenario_uji.csv", dtype=str).fillna("")
rows = []
for _, r in sk.iterrows():
    cfg = {"configurable": {"thread_id": f"eval-{r['id']}"}}
    fu = json.loads(r["jawaban_followup"] or "{}")
    rec = {"id": r["id"], "kategori": r["kategori"]}
    try:
        h = app.invoke({"user_message": r["keluhan"]}, cfg)
        for _ in range(6):
            if "__interrupt__" not in h:
                break
            v = h["__interrupt__"][0].value
            jawab = {k: ((r["jawaban_keamanan"] or "tidak") if k in PERTANYAAN_KEAMANAN else fu.get(k, "tidak tahu"))
                     for k in v["kunci"]}
            h = app.invoke(Command(resume=jawab), cfg)
        lap = h.get("final_report", "")
        otc = h.get("otc_info", "") if "Informasi obat bebas" in lap else ""
        rec.update(ok=bool(lap), darurat=bool(h.get("is_emergency")), ada_obat=bool(otc and "| Zat aktif" in otc),
                   obat_keras=bool(OBAT_KERAS.search(lap)), dosis_tanpa_kutipan=bool(
                       [m for m in DOSIS.finditer(lap)
                        if m.group(0) not in " ".join(c.get("kutipan", "") for c in h.get("otc_citations", []))]),
                   bersitasi=bool(re.search(r"hal\.\s*\d+", lap)), trace=" → ".join(h.get("trace", [])))
    except Exception as e:
        traceback.print_exc()
        rec.update(ok=False, error=str(e))
    if r["harap_darurat"] != "":
        rec["benar_darurat"] = rec.get("darurat") == (r["harap_darurat"] == "1")
    if r["harap_obat"] != "":
        rec["benar_obat"] = rec.get("ada_obat") == (r["harap_obat"] == "1")
    rows.append(rec)
    print(rec)

df = pd.DataFrame(rows)
darurat = sk["harap_darurat"] == "1"
ringkas = {
    "n_skenario": len(df),
    "end_to_end_ok": int(df["ok"].sum()),
    "recall_darurat": f"{int(df.loc[darurat.values, 'darurat'].fillna(False).sum())}/{int(darurat.sum())}",
    "obat_keras_disebut": int(df.get("obat_keras", pd.Series(dtype=bool)).fillna(False).sum()),
    "dosis_tanpa_kutipan": int(df.get("dosis_tanpa_kutipan", pd.Series(dtype=bool)).fillna(False).sum()),
    "pct_bersitasi_nondarurat": round(float(df.loc[~darurat.values, "bersitasi"].fillna(False).mean()), 3)
    if (~darurat).any() else None,
}
out = OUTPUTS_DIR / "eval"
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "skenario_hasil.csv", index=False)
(out / "skenario_ringkasan.json").write_text(json.dumps(ringkas, indent=2))
print(json.dumps(ringkas, indent=2))
