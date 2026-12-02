"""State bersama seluruh agen (Guide §8.1)."""
import operator
from typing import Annotated, TypedDict


class SehatState(TypedDict, total=False):
    user_message: str
    user_answers: dict
    followup_count: int
    profile: dict                 # {"usia": 20, "jenis_kelamin": "F", "durasi_hari": 3, "suhu": 38.2, "kelompok_risiko": False}
    evidences: list[str]          # kode DDXPlus, mis. ["E_91", "E_201"]
    free_symptoms: list[str]      # gejala dalam kata-kata pengguna
    missing_info: list[str]
    red_flags: list[str]
    is_emergency: bool
    top3: list[dict]              # [{"penyakit": "URTI", "p": 0.41, "severity": 4}, ...]
    max_severity: int             # severity paling berat (angka terkecil) di top-3 dengan p >= SERIOUS_PROB
    out_of_scope: bool
    oos_alasan: str               # model_belum_ada | tanpa_gejala_cocok | kata_kunci | keyakinan_rendah | ""
    health_info: str
    citations: list[dict]
    allow_selfcare: bool
    safety_answers: dict          # jawaban 4 pertanyaan keamanan obat
    otc_info: str
    otc_citations: list[dict]
    review_passed: bool
    review_feedback: str
    revision_count: int
    final_report: str
    trace: Annotated[list[str], operator.add]
