"""5. OTC Medication Agent: gejala -> zat aktif di whitelist (Guide §6.2).

- Hanya zat aktif di config/otc_whitelist.csv (obat bebas / bebas terbatas).
- Dicocokkan ke GEJALA, bukan penyakit.
- Teks disusun dari template: LLM tidak pernah menulis angka dosis.
- 4 pertanyaan keamanan diajukan lewat interrupt(); satu "ya" -> rujuk ke apoteker.
"""
from functools import lru_cache
from pathlib import Path

import pandas as pd
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from sehatrantau.settings import OTC_WHITELIST_PATH, RINGKASAN_ULASAN_PATH

PERTANYAAN_KEAMANAN = {
    "alergi_obat": "Apakah kamu punya alergi obat? (ya/tidak)",
    "hamil_menyusui": "Apakah kamu sedang hamil atau menyusui? (ya/tidak)",
    "penyakit_hati_ginjal_lambung": "Apakah kamu punya penyakit hati, ginjal, atau lambung? (ya/tidak)",
    "obat_lain": "Apakah kamu sedang minum obat lain? (ya/tidak)",
}
SINONIM = {
    "demam": ["demam", "meriang", "panas", "menggigil", "fever"],
    "nyeri": ["nyeri", "sakit kepala", "pusing", "pegal", "linu", "ngilu", "sakit"],
    "bersin": ["bersin", "pilek", "hidung meler"],
    "hidung gatal": ["hidung gatal", "gatal hidung", "alergi"],
    "nyeri ulu hati": ["ulu hati", "maag", "perih lambung", "kembung", "begah", "asam lambung"],
    "diare ringan": ["diare", "mencret", "bab cair"],
    "cegah dehidrasi": ["diare", "mencret", "muntah", "lemas"],
}
PLACEHOLDER = "(salin dari pedoman)"


@lru_cache
def whitelist() -> pd.DataFrame:
    return pd.read_csv(OTC_WHITELIST_PATH).fillna("")


def _ya(v) -> bool:
    return str(v).strip().lower() in {"ya", "y", "iya", "yes", "punya", "sedang", "1", "true"}


def cocokkan_gejala(free_symptoms: list[str], user_message: str) -> dict[str, list[str]]:
    """Return {zat_aktif: [gejala_target yang cocok]} secara deterministik."""
    teks = (" ".join(free_symptoms) + " " + user_message).lower()
    hasil = {}
    for _, w in whitelist().iterrows():
        cocok = [g for g in str(w["gejala_target"]).split(";") if g
                 and any(s in teks for s in SINONIM.get(g.strip(), [g.strip()]))]
        if cocok:
            hasil[w["zat_aktif"]] = cocok
    return hasil


class PemetaanLLM(BaseModel):
    gejala_target: list[str] = Field(default_factory=list, description="gejala_target dari DAFTAR yang dialami pengguna")


def _ringkasan_ulasan(zat: str) -> str:
    if not RINGKASAN_ULASAN_PATH.exists():
        return ""
    df = pd.read_csv(RINGKASAN_ULASAN_PATH)
    d = df[df["zat_aktif"] == zat]
    if d.empty:
        return ""
    n = int(d["n_ulasan"].sum())
    r = (d["rating_rata2"] * d["n_ulasan"]).sum() / n
    return f"Ringkasan ulasan pengguna (UCI Drugs.com): rating rata-rata {r:.1f}/10 dari {n} ulasan — bukan ukuran khasiat."


def run(state):
    jawab = state.get("safety_answers")
    if not jawab:
        jawab = interrupt({"pertanyaan": list(PERTANYAAN_KEAMANAN.values()),
                           "kunci": list(PERTANYAAN_KEAMANAN.keys())})
    if any(_ya(v) for v in jawab.values()):
        return {"safety_answers": jawab, "otc_citations": [],
                "otc_info": "Karena ada kondisi khusus (alergi/hamil/menyusui/penyakit penyerta/obat lain), "
                            "informasi obat tidak ditampilkan. Silakan konsultasikan ke apoteker atau dokter.",
                "trace": ["medication"]}

    cocok = cocokkan_gejala(state.get("free_symptoms", []), state.get("user_message", ""))
    try:  # LLM hanya memetakan parafrase ke gejala_target yang sudah ada di whitelist
        from sehatrantau.llm import get_llm
        targets = sorted({g for gs in whitelist()["gejala_target"] for g in str(gs).split(";") if g})
        m = get_llm().with_structured_output(PemetaanLLM).invoke(
            f"DAFTAR: {targets}\nKELUHAN: {state.get('user_message', '')}\nGEJALA: {state.get('free_symptoms', [])}\n"
            "Pilih gejala_target dari DAFTAR yang benar-benar dialami pengguna.")
        for _, w in whitelist().iterrows():
            extra = [g for g in str(w["gejala_target"]).split(";") if g in m.gejala_target]
            if extra:
                cocok[w["zat_aktif"]] = sorted(set(cocok.get(w["zat_aktif"], []) + extra))
    except Exception as e:
        print(f"[medication] pemetaan LLM dilewati: {e}")

    if not cocok:
        return {"safety_answers": jawab, "otc_citations": [], "trace": ["medication"],
                "otc_info": "Tidak ada obat bebas di daftar kami yang sesuai dengan gejalamu. Tanyakan apoteker bila perlu."}

    sitasi, baris, ulasan = [], [], []
    for zat, gejala in cocok.items():
        w = whitelist()[whitelist()["zat_aktif"] == zat].iloc[0]
        catatan = "Ikuti aturan pakai pada kemasan atau tanyakan apoteker."
        if w["peringatan_utama"] and w["peringatan_utama"] != PLACEHOLDER:
            catatan += f" Peringatan: {w['peringatan_utama']}"
        try:
            from sehatrantau.llm import get_retriever
            docs = get_retriever("obat", k=1).invoke(f"{zat} {w['nama_en']} peringatan aturan pakai")
        except Exception as e:
            print(f"[medication] retriever obat gagal: {e}")
            docs = []
        for d in docs:
            hal = d.metadata.get("page", 0) + 1
            sumber = Path(d.metadata.get("source", "?")).name
            sitasi.append({"zat_aktif": zat, "sumber": sumber, "hal": hal, "kutipan": d.page_content[:600]})
            catatan += f" [{sumber} hal.{hal}]"
        if w["halaman_pedoman"]:
            catatan += f" [Pedoman Obat Bebas hal.{w['halaman_pedoman']}]"
        baris.append(f"| {' / '.join(gejala)} | {zat} | {w['golongan']} | {catatan} |")
        if u := _ringkasan_ulasan(zat):
            ulasan.append(f"- {zat}: {u}")

    teks = ("| Gejala | Zat aktif | Golongan | Catatan |\n| --- | --- | --- | --- |\n" + "\n".join(baris)
            + ("\n\n" + "\n".join(ulasan) if ulasan else "")
            + "\n\nTanyakan apoteker bila ragu, sedang minum obat lain, atau punya penyakit lain. "
              "Bila tidak membaik dalam beberapa hari (lihat batas pada kemasan/pedoman), periksa ke dokter.")
    return {"safety_answers": jawab, "otc_info": teks, "otc_citations": sitasi, "trace": ["medication"]}
