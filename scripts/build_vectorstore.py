"""Bangun vector store Chroma dari PDF di data/docs (Guide §4, §9 langkah 6).

Pemakaian:
    python scripts/build_vectorstore.py [--reset]

Aturan koleksi berdasarkan nama file PDF:
    nama mengandung "obat"  -> koleksi `obat` (Pedoman Penggunaan Obat Bebas & Bebas Terbatas)
    selain itu              -> koleksi `ppk`  (Panduan Praktik Klinis FKTP, info kampus, dll.)
Chunk 1.000 karakter, overlap 150; metadata: source, page, koleksi.
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")
import argparse
import shutil

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from sehatrantau.llm import get_vectorstore
from sehatrantau.settings import DOCS_DIR, VECTORSTORE_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--reset", action="store_true", help="hapus vector store lama dulu")
args = ap.parse_args()
if args.reset and VECTORSTORE_DIR.exists():
    shutil.rmtree(VECTORSTORE_DIR)
    VECTORSTORE_DIR.mkdir()

pdfs = sorted(DOCS_DIR.glob("*.pdf"))
if not pdfs:
    raise SystemExit(f"Tidak ada PDF di {DOCS_DIR}. Unduh dokumen sesuai Guide §4 dulu.")

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150,
                                          separators=["\n\n", "\n", ". ", " ", ""])
for pdf in pdfs:
    koleksi = "obat" if "obat" in pdf.name.lower() else "ppk"
    pages = PyPDFLoader(str(pdf)).load()
    chunks = splitter.split_documents(pages)
    for c in chunks:
        c.metadata.update({"source": pdf.name, "koleksi": koleksi})
    vs = get_vectorstore(koleksi)
    for i in range(0, len(chunks), 200):
        vs.add_documents(chunks[i:i + 200])
    print(f"{pdf.name}: {len(pages)} halaman -> {len(chunks)} chunk -> koleksi '{koleksi}'")

for q, kol in [("tanda bahaya demam berdarah kapan dirujuk", "ppk"), ("peringatan parasetamol", "obat")]:
    try:
        hasil = get_vectorstore(kol).similarity_search(q, k=2)
        print(f"\nUji '{q}' ({kol}):")
        for d in hasil:
            print(f"  - {d.metadata['source']} hal.{d.metadata['page'] + 1}: {d.page_content[:120]!r}")
    except Exception as e:
        print(f"Uji {kol} gagal: {e}")
