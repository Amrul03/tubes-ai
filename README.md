# SehatRantau — Multi-Agent System (LangGraph + LangChain)

Indikasi awal keluhan kesehatan mahasiswa rantau. **Bukan diagnosis, bukan resep.** Tanda bahaya → IGD / **119**.
Panduan lengkap: [docs/GUIDE_SehatRantau_MAS.md](docs/GUIDE_SehatRantau_MAS.md).

## Setup

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -e .
copy .env.example .env   # lalu isi GOOGLE_API_KEY
```

## Urutan pengerjaan (Guide §9)

| # | Langkah | Perintah |
| --- | --- | --- |
| 2 | **Opsi B (dipakai tim):** unduh Kaggle *Disease Symptom Prediction* (itachi9604), taruh `dataset.csv` (atau `Training.csv` + `Testing.csv`) di `data/raw/kaggle/` | `python scripts/prepare_kaggle.py data/raw/kaggle data/processed` |
| 2b | Cek/verifikasi severity 41 penyakit (nilai awal, konsultasikan ke dosen) | edit `config/severity_penyakit_kaggle.csv` |
| 3 | Kamus gejala Indonesia (draf 131 gejala sudah terisi; tim periksa & tambah sinonim di skrip) | `python scripts/isi_kamus_gejala.py` |
| 4 | Latih model (StratifiedKFold 5 pada baris unik) | `python scripts/train_classifier_kaggle.py` |
| 5 | Isi `config/otc_whitelist.csv` dari PDF pedoman; unduh UCI 462 ke `data/raw/uci_drug/` | `python scripts/prepare_drug_reviews.py data/raw/uci_drug config/otc_whitelist.csv data/processed` |
| 6 | Taruh PDF PPK FKTP & Pedoman Obat Bebas (nama file mengandung "obat") di `data/docs/` | `python scripts/build_vectorstore.py` |
| 8 | LangGraph Studio | `langgraph dev` |
| 9 | Skenario uji (lengkapi jadi 40 baris) | `python scripts/run_eval.py` |
| 10 | Demo terminal / ekspor graf | `python scripts/chat.py` · `python scripts/chat.py --graph-png` |

Skrip Opsi A (DDXPlus: `prepare_ddxplus.py`, `train_classifier.py`) tetap disimpan sebagai alternatif.

## Struktur

```text
config/        red_flags.yaml, otc_whitelist.csv, kamus_gejala_id.csv
data/          raw/ (ddxplus, uci_drug), processed/, docs/ (PDF RAG)
models/        classifier.joblib
vectorstore/   Chroma (koleksi ppk & obat)
src/sehatrantau/
  settings.py  path + parameter .env
  state.py     SehatState
  llm.py       get_llm(), get_embeddings(), get_retriever()
  graph.py     graf LangGraph (diekspor sebagai `graph` untuk Studio)
  agents/      intake, triage, classifier, health_info, medication, reviewer, nodes
scripts/       prepare_*, train_classifier, build_vectorstore, chat, run_eval
tests/         skenario_uji.csv
outputs/       sesi/, eval/, graph.png
```

Graf tetap bisa di-import walau model/vector store/API key belum ada: agen otomatis
jatuh ke mode aman (aturan deterministik, "di luar cakupan model"), sehingga Studio bisa dibuka sejak awal.
