"""4. Health Info Agent — layanan AI wajib (RAG atas PPK FKTP Kemenkes) (Guide §8.5)."""
from pathlib import Path

from sehatrantau.settings import SELFCARE_MAX_DAYS

PROMPT = """Kamu asisten informasi kesehatan untuk mahasiswa. Jawab HANYA dari KONTEKS.
Jika konteks tidak memuat jawabannya, tulis "tidak ditemukan di pedoman".
Jangan menulis diagnosis pasti; gunakan "kemungkinan". Sertakan [sumber hal.X] di setiap poin.
Jangan menyebut nama obat atau dosis apa pun.
Gunakan bahasa yang hangat dan tidak menghakimi: sebut fakta durasi keluhan, beri satu langkah
konkret berikutnya, dan hindari kalimat menakut-nakuti. Sebutkan kapan harus ke dokter.
Susun dengan subjudul: "Gambaran singkat", "Yang bisa kamu lakukan sekarang", "Kapan harus ke dokter".

KEMUNGKINAN KONDISI: {kandidat}
KELUHAN: {keluhan}
DURASI: {durasi}
CATATAN REVIEWER (jika ada): {feedback}

KONTEKS:
{konteks}"""


def boleh_swamedikasi(state) -> bool:
    """Guide §5.3: tidak ada severity <= 2 (p >= SERIOUS_PROB), gejala < 3 hari, bukan kelompok berisiko."""
    p = state.get("profile", {})
    return (state.get("max_severity", 5) >= 3
            and p.get("durasi_hari", 99) < SELFCARE_MAX_DAYS
            and p.get("usia", 0) >= 15
            and not p.get("kelompok_risiko", False))


def run(state):
    from sehatrantau.llm import get_llm, get_retriever

    kandidat = [] if state.get("out_of_scope") else [t["penyakit"] for t in state.get("top3", [])]
    query = "; ".join(kandidat + state.get("free_symptoms", [])) or state.get("user_message", "")
    try:
        docs = get_retriever("ppk", k=4).invoke(query)
    except Exception as e:
        print(f"[health_info] retriever gagal: {e}")
        docs = []
    if not docs:  # vector store kosong: jangan minta LLM mengarang tanpa konteks
        return {"health_info": "_Dokumen pedoman Kemenkes (PPK FKTP) belum dimuat ke sistem, jadi penjelasan "
                               "berbasis pedoman belum bisa ditampilkan._",
                "allow_selfcare": boleh_swamedikasi(state), "citations": [], "trace": ["health_info"]}
    konteks = "\n\n".join(
        f"[{Path(d.metadata.get('source', '?')).name} hal.{d.metadata.get('page', 0) + 1}] {d.page_content}"
        for d in docs) or "(kosong)"
    try:
        teks = get_llm().invoke(PROMPT.format(
            kandidat=kandidat or "di luar cakupan model", keluhan=state.get("user_message", ""),
            durasi=f"{state.get('profile', {}).get('durasi_hari', '?')} hari",
            konteks=konteks, feedback=state.get("review_feedback") or "-")).content
        if isinstance(teks, list):  # beberapa model mengembalikan list blok
            teks = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in teks)
    except Exception as e:
        print(f"[health_info] LLM gagal: {e}")
        teks = "Informasi pedoman belum dapat ditampilkan. Silakan periksa ke Puskesmas/klinik kampus."
    return {"health_info": teks, "allow_selfcare": boleh_swamedikasi(state),
            "citations": [{"sumber": Path(d.metadata.get("source", "?")).name,
                           "hal": d.metadata.get("page", 0) + 1} for d in docs],
            "trace": ["health_info"]}
