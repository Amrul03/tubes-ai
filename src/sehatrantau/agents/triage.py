"""2. Triage Agent: cek tanda bahaya SEBELUM model ML (Guide §6.1).

Aturan deterministik dari config/red_flags.yaml adalah penentu utama.
LLM hanya MENAMBAH deteksi (mengenali parafrase), tidak pernah membatalkan.
"""
from functools import lru_cache

import yaml
from pydantic import BaseModel, Field

from sehatrantau.settings import RED_FLAGS_PATH


@lru_cache
def load_red_flags() -> dict:
    return yaml.safe_load(RED_FLAGS_PATH.read_text(encoding="utf-8"))


def cek_aturan(teks: str) -> list[str]:
    t = teks.lower()
    hasil = []
    for rf in load_red_flags()["tanda_bahaya"]:
        kena = any(p.lower() in t for p in rf.get("pola", []))
        if not kena and rf.get("semua"):
            kena = all(any(s.lower() in t for s in grup) for grup in rf["semua"])
        if kena:
            hasil.append(rf["nama"])
    return hasil


class DeteksiLLM(BaseModel):
    tanda_bahaya: list[str] = Field(default_factory=list,
                                    description="nama tanda bahaya dari DAFTAR yang jelas dialami pengguna; kosong bila tidak ada")


PROMPT = """Kamu petugas triase. Periksa apakah cerita pengguna memuat salah satu tanda bahaya pada DAFTAR,
termasuk bila diungkapkan dengan bahasa sehari-hari/parafrase. Pilih nama persis dari DAFTAR.
Jangan memilih bila hanya disebut sebagai sesuatu yang TIDAK dialami.

DAFTAR: {daftar}

CERITA: {teks}"""


def run(state):
    teks = state.get("user_message", "") + " " + " ".join(map(str, (state.get("user_answers") or {}).values()))
    teks += " " + " ".join(state.get("free_symptoms", []))
    flags = cek_aturan(teks)
    nama_valid = [rf["nama"] for rf in load_red_flags()["tanda_bahaya"]]
    try:
        from sehatrantau.llm import get_llm
        d = get_llm().with_structured_output(DeteksiLLM).invoke(PROMPT.format(daftar=nama_valid, teks=teks))
        flags += [f for f in d.tanda_bahaya if f in nama_valid and f not in flags]
    except Exception as e:
        print(f"[triage] LLM tidak tersedia, aturan saja: {e}")
    return {"red_flags": flags, "is_emergency": bool(flags), "trace": ["triage"]}
