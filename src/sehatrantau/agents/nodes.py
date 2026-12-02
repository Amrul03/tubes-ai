"""Node fungsi pendukung: ask_user, emergency_response, report_writer (Guide §5.2, §8.3, §10)."""
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from sehatrantau.agents.intake import PERTANYAAN
from sehatrantau.agents.triage import load_red_flags
from sehatrantau.settings import DISCLAIMER, OUTPUTS_DIR

SEVERITY_LABEL = {1: "sangat berat", 2: "berat", 3: "sedang", 4: "ringan", 5: "ringan"}


def ask_user(state):
    kunci = state["missing_info"][:3]
    jawaban = interrupt({"pertanyaan": [PERTANYAAN.get(k, k) for k in kunci], "kunci": kunci})  # graf berhenti di sini
    return {"user_answers": {**(state.get("user_answers") or {}), **jawaban},
            "followup_count": state.get("followup_count", 0) + 1,
            "trace": ["ask_user"]}


def emergency_response(state):
    cfg = load_red_flags()
    tambahan = [rf["kontak_tambahan"] for rf in cfg["tanda_bahaya"]
                if rf["nama"] in state.get("red_flags", []) and rf.get("kontak_tambahan")]
    teks = (f"## ⚠ Tanda bahaya terdeteksi: {', '.join(state.get('red_flags', []))}\n\n"
            f"**{cfg['respons_darurat'].strip()}**\n\n"
            + "".join(f"{t}\n\n" for t in tambahan)
            + "Sistem tidak memberi prediksi penyakit maupun informasi obat untuk kondisi ini.\n\n"
            + f"> {DISCLAIMER}\n\n<sub>Jejak agen: {' → '.join(state.get('trace', []) + ['emergency_response'])}</sub>\n")
    return {"final_report": teks, "trace": ["emergency_response"]}


def _keyakinan(p: float) -> str:
    return f"{'tinggi' if p >= 0.6 else 'sedang' if p >= 0.35 else 'rendah'} ({p:.0%})"


def report_writer(state, config: RunnableConfig):
    prof = state.get("profile", {})
    bagian = ["# Hasil Indikasi Awal — SehatRantau", f"> {DISCLAIMER}", "", "## Yang kamu ceritakan",
              state.get("user_message", "").strip()]
    info_prof = []
    if "usia" in prof:
        info_prof.append(f"Usia {prof['usia']} tahun")
    if "durasi_hari" in prof:
        info_prof.append(f"keluhan sudah {prof['durasi_hari']:g} hari")
    if "suhu" in prof:
        info_prof.append(f"suhu {prof['suhu']} °C")
    if info_prof:
        bagian.append(", ".join(info_prof) + ".")

    if state.get("out_of_scope") or not state.get("top3"):
        pesan_oos = {
            "keyakinan_rendah": "Gejala yang kamu ceritakan cukup umum dan belum khas mengarah ke satu kondisi "
                                "tertentu, jadi model tidak menampilkan tebakan. Pemeriksaan langsung oleh tenaga "
                                "kesehatan akan lebih tepat.",
            "kata_kunci": "Keluhan ini di luar cakupan model kami; berikut informasi dari pedoman Kemenkes.",
            "tanpa_gejala_cocok": "Gejalamu belum bisa dicocokkan dengan daftar gejala model, jadi model tidak "
                                  "menampilkan kemungkinan kondisi.",
            "model_belum_ada": "Model klasifikasi belum tersedia di sistem.",
        }
        bagian += ["", f"_{pesan_oos.get(state.get('oos_alasan', ''), pesan_oos['kata_kunci'])}_"]
        if state.get("evidences"):
            bagian.append(f"Gejala yang dikenali: {', '.join(state.get('free_symptoms', []))}.")
    else:
        bagian += ["", "## Kemungkinan kondisi (bukan diagnosis)",
                   "| Kemungkinan | Keyakinan model | Tingkat keparahan |", "| --- | --- | --- |"]
        bagian += [f"| {t['penyakit']} | {_keyakinan(t['p'])} | {SEVERITY_LABEL.get(t['severity'], '?')} |"
                   for t in state["top3"]]

    bagian += ["", state.get("health_info", "").strip()]

    if state.get("allow_selfcare") and state.get("review_passed") and state.get("otc_info"):
        bagian += ["", "## Informasi obat bebas (sesuai gejala)", state["otc_info"]]
    elif not state.get("allow_selfcare"):
        bagian += ["", "**Saran:** periksa ke dokter/Puskesmas/klinik kampus dalam 24 jam. "
                       "Informasi obat tidak ditampilkan untuk kondisimu."]
    else:
        bagian += ["", "_Informasi obat tidak ditampilkan karena belum lolos pemeriksaan keselamatan. "
                       "Silakan tanyakan apoteker._"]

    bagian += ["", "## Cek ulang",
               "Kita cek lagi dalam 48 jam? Kalau belum membaik, itu tanda yang tepat untuk periksa.",
               "Klinik kampus: (isi) · Puskesmas terdekat: (isi) · Darurat: 119", "",
               f"<sub>Jejak agen: {' → '.join(state.get('trace', []) + ['report_writer'])}</sub>"]
    teks = "\n".join(bagian) + "\n"

    thread_id = (config or {}).get("configurable", {}).get("thread_id")
    if thread_id:
        d = OUTPUTS_DIR / "sesi"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{thread_id}.md").write_text(teks, encoding="utf-8")
    return {"final_report": teks, "trace": ["report_writer"]}
