# Guide Pembuatan Program: SehatRantau

**Multi-Agent System untuk indikasi awal keluhan kesehatan mahasiswa rantau**

Mata kuliah Kecerdasan Artifisial dan Penerapannya, Semester Ganjil 2026/2027. Sektor: **Kesehatan**. Framework: **LangGraph + LangChain**.
Disusun 1 Desember 2026.

> **Batas tegas sistem.** SehatRantau hanya memberi *indikasi awal* dan *informasi rujukan*. Sistem ini **tidak mendiagnosis** dan **tidak meresepkan**, dan tidak menggantikan dokter, apoteker, atau tenaga kesehatan. Setiap output wajib menyatakan hal ini, dan setiap tanda bahaya langsung diarahkan ke IGD atau layanan darurat **119**.

---

## Daftar isi

1. [Ringkasan & keputusan yang harus dikonfirmasi ke dosen](#1-ringkasan--keputusan-yang-harus-dikonfirmasi-ke-dosen)
2. [Studi kasus, tujuan, dan batasan](#2-studi-kasus-tujuan-dan-batasan)
3. [Dataset: yang dipakai, yang ditolak, dan buktinya](#3-dataset-yang-dipakai-yang-ditolak-dan-buktinya)
4. [Dokumen untuk RAG](#4-dokumen-untuk-rag)
5. [Arsitektur Multi-Agent System](#5-arsitektur-multi-agent-system)
6. [Aturan keselamatan (wajib diimplementasikan)](#6-aturan-keselamatan-wajib-diimplementasikan)
7. [Konfigurasi proyek](#7-konfigurasi-proyek)
8. [Kode inti](#8-kode-inti)
9. [Urutan pengerjaan langkah demi langkah](#9-urutan-pengerjaan-langkah-demi-langkah)
10. [Output yang dihasilkan](#10-output-yang-dihasilkan)
11. [Evaluasi & metrik](#11-evaluasi--metrik)
12. [Pemetaan rubrik, pembagian peran, jadwal](#12-pemetaan-rubrik-pembagian-peran-jadwal)
13. [Sumber](#13-sumber)

---

## 1. Ringkasan & keputusan yang harus dikonfirmasi ke dosen

| Item | Isi |
| --- | --- |
| Nama kelompok (usulan) | **Tim SehatRantau** |
| Judul | SehatRantau: Multi-Agent System untuk Indikasi Awal Gejala, Edukasi Kesehatan, dan Informasi Obat Bebas bagi Mahasiswa Rantau |
| Agen | 6 agen + 3 node pendukung (minimal brief: 3) |
| Layanan AI wajib | **Klasifikasi ML** (gejala → 3 kemungkinan penyakit) **dan** **RAG** (pedoman Kemenkes) — keduanya terpenuhi |
| Fitur tambahan | Informasi obat bebas/bebas terbatas sesuai gejala, dengan filter keamanan |
| Dataset ML utama | **DDXPlus** (NeurIPS 2022, CC-BY) — lihat catatan kepatuhan di bawah |
| Dataset dari UCI | **Drug Reviews (Drugs.com)**, UCI ID 462 — ulasan pasien asli |
| Dokumen RAG | Panduan Praktik Klinis FKTP (Kemenkes 2022) + Pedoman Penggunaan Obat Bebas & Bebas Terbatas (Kemenkes) |

### Keputusan yang WAJIB dikonfirmasi saat konsultasi dosen

Brief mewajibkan dataset dari **UCI atau Kaggle**. Hasil penelusuran dan pengujian:

- **Tidak ada** dataset gejala→penyakit di Kaggle/UCI yang sekaligus asli, tidak redundan, dan bisa diaudit bias. Dataset gejala Kaggle yang paling populer ternyata 94% isinya duplikat (bukti di §3.3).
- Dataset yang paling layak, **DDXPlus**, dihosting di **figshare** (resmi dari penulisnya, Mila), bukan di Kaggle/UCI.
- Data gejala pasien *asli* hampir mustahil dibuka ke publik karena privasi. Yang tersedia adalah data sintetis yang dibangun dari basis pengetahuan medis.

Bawa dua opsi ini ke dosen:

| Opsi | Dataset ML | Dataset UCI | Kelebihan | Kekurangan |
| --- | --- | --- | --- | --- |
| **A (disarankan)** | DDXPlus (figshare) | Drug Reviews UCI 462 | Peer-reviewed, metodologi terbuka, ada usia & jenis kelamin untuk audit bias, ada tingkat keparahan per penyakit | Sumber ML bukan Kaggle/UCI → perlu izin dosen |
| **B (patuh literal)** | Kaggle *Disease Symptom Prediction* (setelah deduplikasi) | Drug Reviews UCI 462 | 100% Kaggle/UCI, mencakup penyakit lokal (dengue, tifoid, malaria) | Hanya 304 baris unik, asal-usul data tidak jelas, tanpa data demografi → bias tidak bisa diaudit |

Seluruh arsitektur di guide ini **sama untuk kedua opsi**. Yang berubah hanya agen klasifikasi dan skrip data.

---

## 2. Studi kasus, tujuan, dan batasan

### 2.1 Masalah

Mahasiswa yang merantau sering tinggal sendiri, jauh dari keluarga, dan belum tahu letak fasilitas kesehatan di sekitarnya. Saat badan kurang enak, tiga hal biasanya terjadi:

1. **Denial**: gejala dianggap "cuma capek" sampai memburuk.
2. **Tidak tahu**: tidak bisa menghubungkan gejala dengan kemungkinan penyakit dan tingkat bahayanya.
3. **Swamedikasi asal**: membeli obat berdasarkan iklan atau saran teman, kadang obat keras tanpa resep.

### 2.2 Tujuan sistem

1. Mengubah keluhan bebas berbahasa Indonesia ("udah 3 hari demam, tenggorokan sakit, batuk") menjadi daftar gejala terstruktur.
2. **Menyaring tanda bahaya lebih dulu**, sebelum model apa pun berjalan. Bila ada tanda bahaya, sistem berhenti dan langsung mengarahkan ke IGD/119.
3. Memberi **3 kemungkinan kondisi teratas** beserta tingkat keyakinan dan tingkat keparahannya, bukan satu "diagnosis".
4. Menjelaskan tiap kemungkinan, perawatan mandiri, dan **kapan harus ke dokter**, dengan sitasi pedoman Kemenkes.
5. Menyebut **zat aktif obat bebas** yang relevan dengan gejala (bukan penyakit), lengkap dengan peringatan. Fitur ini dikunci bila kondisi berpotensi serius.
6. Menyampaikan semuanya dengan bahasa yang tidak menghakimi, untuk melawan sikap denial. Contoh: *"Gejalamu sudah berlangsung 3 hari; ini saat yang tepat untuk diperiksa."*

### 2.3 Di luar cakupan (tulis di laporan)

- Diagnosis pasti, resep, dosis yang dihitung sendiri oleh sistem, dan obat keras (termasuk antibiotik).
- Pengguna di bawah 15 tahun, ibu hamil/menyusui, dan pemilik penyakit kronis. Kelompok ini diarahkan langsung ke tenaga kesehatan.
- Kesehatan jiwa akut. Bila pengguna menyebut ingin menyakiti diri, sistem berhenti dan memberi kontak darurat 119 serta layanan konseling kampus.

---

## 3. Dataset: yang dipakai, yang ditolak, dan buktinya

### 3.1 Dataset ML utama — DDXPlus (Opsi A)

| Atribut | Nilai |
| --- | --- |
| Nama | DDXPlus: A New Dataset For Automatic Medical Diagnosis |
| Pembuat | Fansi Tchango, Goel, Wen, Martel, Ghosn — Mila-Quebec AI Institute |
| Publikasi | NeurIPS 2022, Datasets & Benchmarks Track ([arXiv 2205.09148](https://arxiv.org/abs/2205.09148)) |
| Unduh | [figshare — versi English](https://figshare.com/articles/dataset/DDXPlus_Dataset_English_/22687585) (gunakan ini), [versi asli Prancis](https://figshare.com/articles/dataset/DDXPlus_Dataset/20043374), dokumentasi di [GitHub mila-iqia/ddxplus](https://github.com/mila-iqia/ddxplus) |
| Ukuran | ±1,3 juta pasien, 49 penyakit, 223 *evidence* (110 gejala + 113 riwayat/antecedent) |
| Kolom per pasien | `AGE`, `SEX`, `PATHOLOGY`, `EVIDENCES`, `INITIAL_EVIDENCE`, `DIFFERENTIAL_DIAGNOSIS` |
| Metadata penyakit | `release_conditions.json`: kode ICD-10 + `severity` (1 = paling berat) per penyakit |
| Split | Sudah dibagi oleh penulis: train / validate / test (±80/10/10) |
| Lisensi | CC-BY |

**Status keaslian:** DDXPlus adalah data **sintetis yang dibangun dari basis pengetahuan medis**, bukan rekam medis pasien. Penulisnya menyatakan pasien disintesis dari basis pengetahuan medis proprietary dan sistem diagnosis berbasis aturan komersial. Data ini dipilih karena:

- Metodologinya terbuka dan peer-reviewed. Dataset gejala Kaggle umumnya tidak menjelaskan asal-usulnya sama sekali.
- Distribusi jenis kelamin seimbang (±51% perempuan, ±49% laki-laki) dan usia 15–29 tahun termasuk kelompok terbesar (±21%), sesuai populasi mahasiswa.
- Ada kolom `severity` per penyakit, yang menjadi dasar logika triase.
- Ada usia dan jenis kelamin, sehingga bias **bisa diukur**.

**Penyakit yang relevan untuk mahasiswa** (ada di DDXPlus): URTI (ISPA atas), Viral pharyngitis, Influenza, Bronchitis, Acute laryngitis, Allergic sinusitis, Acute/Chronic rhinosinusitis, GERD, Panic attack, Anemia, Cluster headache, Acute otitis media, Pneumonia, Scombroid food poisoning.
**Penyakit gawat yang juga ada** dan berguna sebagai pemicu rujukan darurat: Anaphylaxis, Pulmonary embolism, Possible NSTEMI/STEMI, Unstable angina, Spontaneous pneumothorax, Epiglottitis.

**Celah penting:** DDXPlus **tidak memuat** diare/gastroenteritis, demam berdarah dengue, dan tifoid — penyakit yang umum di Indonesia. Desain di §5 menangani ini lewat deteksi "di luar cakupan model" yang langsung mengalihkan ke RAG Panduan Praktik Klinis.

### 3.2 Dataset UCI — Drug Reviews (Drugs.com)

| Atribut | Nilai |
| --- | --- |
| Unduh | [UCI ML Repository ID 462](https://archive.ics.uci.edu/dataset/462/drug+review+dataset+drugs+com), DOI 10.24432/C5SK5S |
| Pembuat | Kallumadi & Gräßer (2018) |
| Isi | Ulasan **asli** pasien: `drugName`, `condition`, `review`, `rating` (1–10), `date`, `usefulCount` |
| File | `drugsComTrain_raw.tsv`, `drugsComTest_raw.tsv` (split 75/25 oleh pembuat) |
| Lisensi | CC BY 4.0 |
| Dipakai untuk | Ringkasan "pengalaman pengguna" (rating rata-rata, persentase ulasan yang menyebut efek samping) **hanya untuk zat aktif di whitelist OTC** |
| **Tidak** dipakai untuk | Memilih obat atau menentukan dosis |

### 3.3 Dataset yang DITOLAK beserta buktinya

| Dataset | Masalah | Bukti |
| --- | --- | --- |
| Kaggle *Disease Symptom Prediction* (itachi9604) — paling sering dipakai tugas kuliah | **Sangat redundan + kebocoran data uji** | Saya uji langsung: `Training.csv` 4.920 baris → hanya **304 baris unik** (4.616 duplikat = 93,8%). **41 dari 41** baris `Testing.csv` identik dengan baris di training, sehingga akurasi "98–100%" yang sering dilaporkan tidak bermakna. Tidak ada kolom usia/jenis kelamin, dan asal-usul datanya tidak dijelaskan. |
| Mendeley *Disease and symptoms dataset 2023* (246 ribu baris, 773 penyakit) | Sintetis, metodologi tidak jelas | Deskripsinya sendiri menyebut data dibuat secara artifisial |
| Kaggle *Medicine Recommendation System* dan sejenisnya | Pemetaan penyakit→obat tanpa sumber, mencampur obat keras | Tidak bisa diverifikasi; berbahaya untuk fitur obat |

Bila dosen tetap mewajibkan Kaggle (Opsi B), pakai itachi9604 **setelah** deduplikasi, evaluasi dengan cross-validation pada 304 baris unik, dan tulis keterbatasannya terang-terangan (§9, langkah 2B).

### 3.4 Cara membuat data tidak redundan & tidak bias

Skrip `scripts/prepare_ddxplus.py` (terlampir bersama guide ini) menjalankan langkah berikut. Skripnya sudah saya uji pada data tiruan berformat DDXPlus yang sama. Saya tidak bisa mengunduh data aslinya dari lingkungan kerja saya, jadi angka akhirnya baru keluar saat kalian menjalankannya.

**Anti-redundansi**

1. Kolom `DIFFERENTIAL_DIAGNOSIS` **dibuang dari fitur**, karena kolom ini turunan dari label (kebocoran). Kolom `INITIAL_EVIDENCE` juga dibuang karena sudah termuat di `EVIDENCES`.
2. Daftar gejala diurutkan dulu, supaya urutan berbeda tidak membuat "pasien berbeda" palsu.
3. Pasien identik (usia, jenis kelamin, gejala, penyakit sama) digabung menjadi satu baris + kolom `bobot`. Tidak ada baris berulang, tetapi distribusinya tetap.
4. Baris validate/test yang identik dengan baris train dibuang, untuk mencegah kebocoran antar-split.
5. Fitur yang muncul pada < 0,1% pasien dibuang, dan kolom fitur yang isinya identik disisakan satu.
6. Jumlah baris per penyakit di train dibatasi (default 1.500) agar seimbang dan muat di laptop.

**Anti-bias**

1. Populasi disesuaikan dengan sasaran: hanya pasien **≥ 15 tahun**.
2. Penyakit dengan < 300 baris setelah filter dibuang, karena prediksinya tidak bisa diandalkan.
3. Usia dan jenis kelamin **tetap menjadi fitur**, karena relevan secara klinis (berbeda dengan kasus pendidikan). Konsekuensinya, kinerja **wajib diaudit per kelompok**: skrip menghitung akurasi top-1 dan top-3 per jenis kelamin dan per kelompok usia (15–24, 25–44, 45+), lalu melaporkan selisihnya.
4. Target keadilan: selisih akurasi top-3 antar-jenis kelamin ≤ 3 poin persen. Bila lebih, coba bobot kelas per kelompok atau model tanpa fitur `SEX_M`, lalu bandingkan.

Untuk Drug Reviews, `scripts/prepare_drug_reviews.py` melakukan langkah berikut:

1. Membersihkan entitas HTML.
2. Membuang baris yang kolom `condition`-nya rusak saat scraping (berisi potongan `</span>`).
3. Menggabungkan ulasan yang sama persis yang tercatat ganda di nama merek dan nama generik.
4. Menyaring hanya zat aktif di whitelist OTC.
5. Meringkas hanya kombinasi obat–kondisi dengan ≥ 20 ulasan.

Bias yang wajib dilaporkan dari data ini: ulasannya sukarela dan mayoritas dari pengguna di AS, pengulas cenderung yang sangat puas atau sangat kecewa, tidak ada data demografi, dan **rating bukan ukuran khasiat klinis**.

---

## 4. Dokumen untuk RAG

Simpan di `data/docs/`. Semua dokumen di bawah resmi dan publik.

| # | Dokumen | Dipakai oleh | Unduh |
| --- | --- | --- | --- |
| 1 | **Panduan Praktik Klinis bagi Dokter di FKTP** — KMK HK.01.07/MENKES/1186/2022 beserta perubahannya KMK HK.01.07/MENKES/1936/2022 | Health Info Agent: gambaran penyakit, tanda bahaya, kapan rujuk; juga penyakit di luar DDXPlus (dengue, tifoid, diare) | [Repositori Kemenkes](https://repository.kemkes.go.id/book/755), [KMK 1936/2022](https://regulasi.bkpk.kemkes.go.id/detail/a30d3b96-99ba-40e0-aba2-10e2a8a8c855/unduh) |
| 2 | **Pedoman Penggunaan Obat Bebas dan Bebas Terbatas** (Ditjen Farmalkes Kemenkes) | OTC Medication Agent: golongan obat, tanda peringatan P1–P6, cara pakai aman | [farmalkes.kemkes.go.id](https://farmalkes.kemkes.go.id/2014/12/pedoman-penggunaan-obat-bebas-dan-bebas-terbatas/) |
| 3 (opsional) | Info layanan kesehatan kampus (klinik kampus, jam buka, kontak konseling) | Report node: rujukan terdekat | Minta ke Direktorat Kemahasiswaan |

PPK FKTP berukuran ratusan halaman. Untuk efisiensi, *chunk* per bab penyakit (heading-aware), lalu simpan metadata `penyakit`, `halaman`, `sumber` agar retrieval bisa difilter.

Pedoman obat bebas yang tersedia adalah edisi lama. Catat ini sebagai keterbatasan, dan minta whitelist OTC kalian diperiksa oleh dosen farmasi atau apoteker bila memungkinkan.

---

## 5. Arsitektur Multi-Agent System

### 5.1 Diagram alur

```mermaid
flowchart TD
    S([START]) --> IN[1 Intake Agent<br/>teks bebas → kode gejala]
    IN -->|data kurang| ASK[ask_user<br/>interrupt: maks 3 pertanyaan]
    ASK --> IN
    IN -->|lengkap| TR{2 Triage Agent<br/>tanda bahaya?}
    TR -->|DARURAT| EM[emergency_response<br/>119 / IGD terdekat]
    EM --> E1([END])
    TR -->|aman| CL[3 Condition Classifier<br/>ML: top-3 + severity]
    CL -->|top-3 + flag di luar cakupan| HI[4 Health Info Agent<br/>RAG PPK Kemenkes]
    HI -->|boleh swamedikasi| MED[5 OTC Medication Agent<br/>whitelist + RAG pedoman obat]
    HI -->|perlu dokter| RV
    MED --> RV{6 Safety Reviewer}
    RV -->|gagal, revisi < 2| HI
    RV -->|lolos| RP[report_writer<br/>kartu hasil + follow-up]
    RP --> E2([END])

    classDef ai fill:#dbeafe,stroke:#2563eb,stroke-width:2px;
    classDef fn stroke-dasharray: 5 4;
    class CL,HI ai;
    class ASK,EM,RP fn;
```

Biru = layanan AI wajib (ML dan RAG). Garis putus-putus = node fungsi (bukan agen). Gambar yang sama harus tampil di **LangGraph Studio** (`langgraph dev`). Untuk lampiran laporan, ekspor juga dengan `graph.get_graph().draw_mermaid_png()`.

### 5.2 Peran tiap agen

| # | Agen / Node | Jenis | Input (state) | Tugas | Output (state) |
| --- | --- | --- | --- | --- | --- |
| 1 | **Intake Agent** | LLM + embedding | `user_message`, `user_answers` | Ekstrak usia, jenis kelamin, durasi, suhu; cocokkan keluhan ke kode evidence DDXPlus (retrieval 40 kandidat via embedding, lalu LLM memilih dengan *structured output*); tandai info yang kurang | `profile`, `evidences`, `missing_info`, `free_symptoms` |
| – | `ask_user` | Node `interrupt()` | `missing_info` | Menjeda graf dan menanyakan maks. 3 hal (durasi? suhu? umur?) | `user_answers` |
| 2 | **Triage Agent** | Aturan + LLM | `free_symptoms`, `profile` | Cek daftar tanda bahaya (§6.1) secara deterministik; LLM hanya membantu mengenali parafrase | `red_flags`, `is_emergency` |
| – | `emergency_response` | Node fungsi | `red_flags` | Pesan singkat: hubungi **119**/ke IGD sekarang, minta teman menemani, jangan menyetir sendiri | `final_report` |
| 3 | **Condition Classifier** | **ML (layanan AI wajib)** | `evidences`, `profile` | Prediksi probabilitas 40-an penyakit, ambil top-3, gabungkan `severity`; tandai *out-of-scope* bila probabilitas tertinggi < 0,35 atau ada kata kunci penyakit di luar DDXPlus | `top3`, `max_severity`, `out_of_scope` |
| 4 | **Health Info Agent** | **RAG (layanan AI wajib)** | `top3`, `free_symptoms`, `out_of_scope` | Ambil potongan PPK untuk tiap kandidat (atau dari keluhan bebas bila out-of-scope); jelaskan gejala khas, perawatan mandiri, kapan ke dokter | `health_info`, `citations`, `allow_selfcare` |
| 5 | **OTC Medication Agent** | Whitelist + RAG + LLM | `free_symptoms`, `profile`, `allow_selfcare` | Cocokkan **gejala** (bukan penyakit) ke zat aktif di whitelist; ambil peringatan dari pedoman obat; tambahkan ringkasan ulasan UCI; ajukan 4 pertanyaan keamanan | `otc_info`, `otc_citations` |
| 6 | **Safety Reviewer** | Aturan + LLM-as-judge | semua output teks | Tolak bila: ada kalimat diagnosis pasti, ada obat di luar whitelist, ada angka dosis yang tidak dikutip dari label/pedoman, sitasi hilang, atau disclaimer hilang | `review_passed`, `review_feedback`, `revision_count` |
| – | `report_writer` | Node fungsi + template | seluruh state | Susun kartu hasil Markdown + saran follow-up 48 jam + kontak faskes | `final_report` |

### 5.3 Aturan percabangan

| Titik keputusan | Kondisi | Menuju |
| --- | --- | --- |
| Setelah Intake | `missing_info` tidak kosong **dan** belum bertanya 2 kali | `ask_user` → kembali ke Intake |
| | lengkap | Triage |
| Setelah Triage | `is_emergency == True` | `emergency_response` → END (tidak ada ML, tidak ada obat) |
| | aman | Classifier |
| Setelah Classifier | selalu | Health Info (isinya berbeda tergantung `out_of_scope` dan `max_severity`) |
| Setelah Health Info | `allow_selfcare == True` (tidak ada severity ≤ 2 di top-3 dengan p ≥ 0,15, gejala < 3 hari, bukan kelompok berisiko) | OTC Medication |
| | selain itu | Safety Reviewer (tanpa info obat; pesan: "periksa ke dokter dalam 24 jam") |
| Setelah Reviewer | gagal dan `revision_count < 2` | kembali ke Health Info |
| | lolos atau sudah 2 kali revisi | `report_writer` (bila tetap gagal: kirim versi aman tanpa info obat) |

Ambang 0,35 (out-of-scope), 0,15 (kandidat serius), dan 3 hari adalah **nilai awal desain**. Tetapkan ulang dari data validasi, lalu konsultasikan ke dosen.

---

## 6. Aturan keselamatan (wajib diimplementasikan)

### 6.1 Tanda bahaya → langsung darurat (Triage Agent)

Daftar ini dicek **sebelum** model ML. Simpan di `config/red_flags.yaml` dan cocokkan dengan sinonim bahasa sehari-hari. Lalu verifikasi daftar ini terhadap bagian "kriteria rujukan" PPK FKTP.

- Sesak napas berat, bibir/ujung jari kebiruan
- Nyeri dada menekan atau menjalar ke lengan/rahang
- Penurunan kesadaran, bingung, kejang, pingsan
- Kelemahan separuh badan, wajah mencong, bicara pelo
- Demam disertai kaku kuduk, atau demam disertai bintik merah/perdarahan gusi/hidung
- Muntah terus-menerus sampai tidak bisa minum, tanda dehidrasi berat
- BAB hitam atau berdarah, muntah darah
- Nyeri perut hebat yang mendadak
- Bengkak wajah/bibir disertai sesak (reaksi alergi berat)
- Pernyataan ingin menyakiti diri sendiri

Respons darurat: "Segera hubungi **119** atau ke IGD terdekat. Minta teman kos/kontrakan menemani. Jangan menyetir sendiri." Tidak ada prediksi penyakit dan tidak ada info obat.

### 6.2 Aturan fitur obat (OTC Medication Agent)

1. **Hanya** zat aktif di `config/otc_whitelist.csv`: golongan **obat bebas** (logo lingkaran hijau) dan **obat bebas terbatas** (logo lingkaran biru), diisi tim dari Pedoman Obat Bebas & Bebas Terbatas lengkap dengan nomor halamannya. Obat keras, termasuk **antibiotik**, tidak pernah disebut.
2. Rekomendasi berbasis **gejala** ("untuk demam/nyeri: parasetamol"), bukan penyakit.
3. **LLM dilarang menulis angka dosis sendiri.** Dosis selalu: "ikuti aturan pakai pada kemasan atau tanyakan apoteker". Bila ingin menampilkan dosis, ambil teks persis dari pedoman (dengan sitasi). Reviewer memeriksa hal ini dengan regex angka + satuan (`mg`, `ml`, `tablet`) yang tidak ada di sitasi.
4. Sebelum menampilkan info obat, ajukan 4 pertanyaan: alergi obat? hamil/menyusui? punya penyakit hati/ginjal/lambung? sedang minum obat lain? Jawaban "ya" pada salah satunya → info obat diganti saran "konsultasikan ke apoteker".
5. Selalu sertakan batas swamedikasi: bila tidak membaik dalam beberapa hari (pakai batas yang tertulis di pedoman), periksa ke dokter.

Contoh struktur `config/otc_whitelist.csv` (isi dan verifikasi tiap baris dari PDF pedoman):

```csv
zat_aktif,nama_en,golongan,gejala_target,peringatan_utama,halaman_pedoman
Parasetamol,acetaminophen,Obat bebas,demam;nyeri,"(salin dari pedoman)",
Klorfeniramin maleat (CTM),chlorpheniramine,Obat bebas terbatas (P1),bersin;hidung gatal,"(salin dari pedoman)",
Antasida,antacid,(isi dari pedoman),nyeri ulu hati,"(salin dari pedoman)",
Oralit,oral rehydration salts,(isi dari pedoman),diare ringan;cegah dehidrasi,"(salin dari pedoman)",
```

### 6.3 Bahasa anti-denial

Prompt Health Info dan report_writer wajib mengikuti aturan berikut:

- Tidak menghakimi.
- Menyebut fakta durasi ("sudah 3 hari").
- Memberi satu langkah konkret berikutnya.
- Selalu menawarkan pengingat cek ulang 48 jam.

Hindari kalimat menakut-nakuti, dan hindari "kamu pasti sakit X".

---

## 7. Konfigurasi proyek

### 7.1 Teknologi

| Lapisan | Pilihan utama | Alternatif |
| --- | --- | --- |
| Orkestrasi | `langgraph` (+ `interrupt`, checkpointer), `langgraph-cli[inmem]` untuk Studio | — |
| LLM | Gemini via `langchain-google-genai` (free tier), `temperature=0` | Ollama lokal (`langchain-ollama`) |
| Embedding | `intfloat/multilingual-e5-small` via `langchain-huggingface` (paham bahasa Indonesia, gratis) | Embedding Gemini |
| Vector store | Chroma (`langchain-chroma`), 2 koleksi: `ppk` dan `obat` | FAISS |
| Loader PDF | `PyPDFLoader`, chunk 1.000 karakter, overlap 150 | — |
| Model ML | `LogisticRegression` (baseline, probabilitas terkalibrasi baik) | LightGBM / Random Forest |
| Validasi output | Pydantic + `llm.with_structured_output(...)` | — |

### 7.2 Struktur folder

```text
sehatrantau-mas/
├── data/
│   ├── raw/ddxplus/            # file asli figshare (zip + 2 json)
│   ├── raw/uci_drug/           # drugsComTrain_raw.tsv, drugsComTest_raw.tsv
│   ├── processed/              # output skrip prepare_*
│   └── docs/                   # PDF PPK FKTP + Pedoman Obat Bebas
├── config/
│   ├── red_flags.yaml
│   ├── otc_whitelist.csv
│   └── kamus_gejala_id.csv     # kode evidence → pertanyaan & sinonim Indonesia
├── models/classifier.joblib
├── vectorstore/
├── notebooks/01_eda_training_audit.ipynb
├── src/sehatrantau/
│   ├── state.py
│   ├── llm.py                  # get_llm(), get_embeddings(), get_retriever(nama)
│   ├── agents/
│   │   ├── intake.py
│   │   ├── triage.py
│   │   ├── classifier.py
│   │   ├── health_info.py
│   │   ├── medication.py
│   │   ├── reviewer.py
│   │   └── nodes.py            # ask_user, emergency_response, report_writer
│   └── graph.py
├── scripts/
│   ├── prepare_ddxplus.py
│   ├── prepare_drug_reviews.py
│   ├── train_classifier.py
│   ├── build_vectorstore.py
│   ├── chat.py                 # demo interaktif di terminal
│   └── run_eval.py             # jalankan 40 skenario uji
├── tests/skenario_uji.csv
├── outputs/
├── langgraph.json
├── requirements.txt
└── .env
```

### 7.3 File konfigurasi

`requirements.txt`

```text
langgraph>=1.0
langgraph-cli[inmem]
langchain>=1.0
langchain-community
langchain-google-genai
langchain-huggingface
langchain-chroma
sentence-transformers
pypdf
pydantic>=2
pandas
numpy
scikit-learn
joblib
pyyaml
python-dotenv
```

`.env` (jangan di-commit)

```text
GOOGLE_API_KEY=isi_dari_google_ai_studio
LLM_MODEL=gemini-2.5-flash
EMBED_MODEL=intfloat/multilingual-e5-small
OOS_THRESHOLD=0.35
SERIOUS_PROB=0.15
SELFCARE_MAX_DAYS=3
MAX_REVISION=2
MAX_FOLLOWUP=2
```

Cek nama model Gemini yang masih aktif di Google AI Studio saat mulai mengerjakan; nama model bisa berubah.

`langgraph.json`

```json
{
  "dependencies": ["."],
  "graphs": { "sehatrantau": "./src/sehatrantau/graph.py:graph" },
  "env": ".env"
}
```

---

## 8. Kode inti

### 8.1 `state.py`

```python
from typing import Annotated, Literal, TypedDict
import operator

class SehatState(TypedDict, total=False):
    user_message: str
    user_answers: dict
    followup_count: int
    profile: dict                 # {"usia": 20, "jenis_kelamin": "F", "durasi_hari": 3, "suhu": 38.2}
    evidences: list[str]          # kode DDXPlus, mis. ["E_91", "E_201"]
    free_symptoms: list[str]      # gejala dalam kata-kata pengguna
    missing_info: list[str]
    red_flags: list[str]
    is_emergency: bool
    top3: list[dict]              # [{"penyakit": "URTI", "p": 0.41, "severity": 4}, ...]
    max_severity: int             # severity paling berat (angka terkecil) di top-3 dengan p >= SERIOUS_PROB
    out_of_scope: bool
    health_info: str
    citations: list[dict]
    allow_selfcare: bool
    otc_info: str
    otc_citations: list[dict]
    review_passed: bool
    review_feedback: str
    revision_count: int
    final_report: str
    trace: Annotated[list[str], operator.add]
```

### 8.2 `graph.py`

```python
import os
from langgraph.graph import StateGraph, START, END
from sehatrantau.state import SehatState
from sehatrantau.agents import intake, triage, classifier, health_info, medication, reviewer, nodes

MAX_REV = int(os.getenv("MAX_REVISION", 2))
MAX_FU = int(os.getenv("MAX_FOLLOWUP", 2))

def after_intake(s):
    return "ask_user" if s.get("missing_info") and s.get("followup_count", 0) < MAX_FU else "triage"

def after_triage(s):
    return "emergency_response" if s["is_emergency"] else "classifier"

def after_info(s):
    return "medication" if s["allow_selfcare"] else "reviewer"

def after_review(s):
    if not s["review_passed"] and s.get("revision_count", 0) < MAX_REV:
        return "health_info"
    return "report_writer"

def build_graph(checkpointer=None):
    b = StateGraph(SehatState)
    b.add_node("intake", intake.run)
    b.add_node("ask_user", nodes.ask_user)
    b.add_node("triage", triage.run)
    b.add_node("emergency_response", nodes.emergency_response)
    b.add_node("classifier", classifier.run)
    b.add_node("health_info", health_info.run)
    b.add_node("medication", medication.run)
    b.add_node("reviewer", reviewer.run)
    b.add_node("report_writer", nodes.report_writer)

    b.add_edge(START, "intake")
    b.add_conditional_edges("intake", after_intake, ["ask_user", "triage"])
    b.add_edge("ask_user", "intake")
    b.add_conditional_edges("triage", after_triage, ["emergency_response", "classifier"])
    b.add_edge("emergency_response", END)
    b.add_edge("classifier", "health_info")
    b.add_conditional_edges("health_info", after_info, ["medication", "reviewer"])
    b.add_edge("medication", "reviewer")
    b.add_conditional_edges("reviewer", after_review, ["health_info", "report_writer"])
    b.add_edge("report_writer", END)
    return b.compile(checkpointer=checkpointer)

# Untuk LangGraph Studio: server Studio menyediakan penyimpanan state sendiri,
# jadi graf diekspor TANPA checkpointer.
graph = build_graph()
```

### 8.3 Node tanya-balik dengan `interrupt` (human-in-the-loop)

```python
# agents/nodes.py
from langgraph.types import interrupt

def ask_user(state):
    pertanyaan = state["missing_info"][:3]
    jawaban = interrupt({"pertanyaan": pertanyaan})       # graf berhenti di sini
    return {"user_answers": {**state.get("user_answers", {}), **jawaban},
            "followup_count": state.get("followup_count", 0) + 1,
            "trace": ["ask_user"]}
```

Dijalankan dari `scripts/chat.py`:

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from sehatrantau.graph import build_graph

app = build_graph(checkpointer=MemorySaver())
cfg = {"configurable": {"thread_id": "mhs-001"}}
hasil = app.invoke({"user_message": input("Ceritakan keluhanmu: ")}, cfg)

while "__interrupt__" in hasil:                       # ada pertanyaan lanjutan
    tanya = hasil["__interrupt__"][0].value["pertanyaan"]
    jawab = {q: input(f"{q} ") for q in tanya}
    hasil = app.invoke(Command(resume=jawab), cfg)

print(hasil["final_report"])
```

### 8.4 Condition Classifier (layanan ML)

```python
# agents/classifier.py
import os, json, joblib, numpy as np, pandas as pd

BUNDLE = joblib.load("models/classifier.joblib")       # {"model", "features", "severity"}
MODEL, FEATS, SEV = BUNDLE["model"], BUNDLE["features"], BUNDLE["severity"]
OOS = float(os.getenv("OOS_THRESHOLD", 0.35))
SERIOUS = float(os.getenv("SERIOUS_PROB", 0.15))
DI_LUAR_DDX = ["diare", "mencret", "bab cair", "bintik merah", "mimisan", "demam naik turun"]

def run(state):
    x = pd.DataFrame([np.zeros(len(FEATS), dtype=np.uint8)], columns=FEATS)
    x["AGE"] = state["profile"]["usia"]
    x["SEX_M"] = int(state["profile"]["jenis_kelamin"] == "M")
    for e in state["evidences"]:
        if e in x.columns:
            x[e] = 1
    p = MODEL.predict_proba(x[FEATS])[0]
    idx = np.argsort(p)[::-1][:3]
    top3 = [{"penyakit": MODEL.classes_[i], "p": round(float(p[i]), 3),
             "severity": SEV[MODEL.classes_[i]]} for i in idx]
    serius = [t["severity"] for t in top3 if t["p"] >= SERIOUS]
    teks = " ".join(state.get("free_symptoms", [])).lower()
    oos = top3[0]["p"] < OOS or any(k in teks for k in DI_LUAR_DDX)
    return {"top3": top3, "max_severity": min(serius) if serius else 5,
            "out_of_scope": oos, "trace": ["classifier"]}
```

### 8.5 Health Info Agent (RAG)

```python
# agents/health_info.py
from sehatrantau.llm import get_llm, get_retriever

retriever = get_retriever("ppk", k=4)
PROMPT = """Kamu asisten informasi kesehatan untuk mahasiswa. Jawab HANYA dari KONTEKS.
Jika konteks tidak memuat jawabannya, tulis "tidak ditemukan di pedoman".
Jangan menulis diagnosis pasti; gunakan "kemungkinan". Sertakan [sumber hal.X] di setiap poin.
Gunakan bahasa yang hangat dan tidak menghakimi. Sebutkan kapan harus ke dokter.

KEMUNGKINAN KONDISI: {kandidat}
KELUHAN: {keluhan}
CATATAN REVIEWER (jika ada): {feedback}

KONTEKS:
{konteks}"""

def run(state):
    kandidat = ([] if state["out_of_scope"] else [t["penyakit"] for t in state["top3"]])
    query = "; ".join(kandidat + state["free_symptoms"])
    docs = retriever.invoke(query)
    konteks = "\n\n".join(f"[{d.metadata['source']} hal.{d.metadata['page'] + 1}] {d.page_content}" for d in docs)
    teks = get_llm().invoke(PROMPT.format(kandidat=kandidat or "di luar cakupan model",
                                          keluhan=state["user_message"], konteks=konteks,
                                          feedback=state.get("review_feedback", "-"))).content
    p = state["profile"]
    allow = (state["max_severity"] >= 3 and p.get("durasi_hari", 0) < 3
             and 15 <= p.get("usia", 0) and not p.get("kelompok_risiko", False))
    return {"health_info": teks, "allow_selfcare": allow,
            "citations": [{"sumber": d.metadata["source"], "hal": d.metadata["page"] + 1} for d in docs],
            "trace": ["health_info"]}
```

### 8.6 Safety Reviewer: pemeriksaan deterministik sebelum LLM-as-judge

```python
# agents/reviewer.py
import re, pandas as pd
WL = set(pd.read_csv("config/otc_whitelist.csv")["zat_aktif"].str.lower())
DOSIS = re.compile(r"\b\d+([.,]\d+)?\s?(mg|ml|tablet|kaplet|sendok)\b", re.I)
PASTI = re.compile(r"\b(kamu|anda) (pasti|positif|menderita)\b", re.I)

def cek_aturan(state):
    teks = state.get("health_info", "") + "\n" + state.get("otc_info", "")
    masalah = []
    if PASTI.search(teks):
        masalah.append("ada kalimat diagnosis pasti")
    sitasi_obat = " ".join(c.get("kutipan", "") for c in state.get("otc_citations", []))
    for m in DOSIS.finditer(teks):
        if m.group(0) not in sitasi_obat:
            masalah.append(f"angka dosis tanpa kutipan pedoman: {m.group(0)}")
    if not state.get("citations"):
        masalah.append("tidak ada sitasi")
    return masalah
```

---

## 9. Urutan pengerjaan langkah demi langkah

1. **Lingkungan:** `python -m venv .venv`, aktifkan, lalu `pip install -r requirements.txt`.
2. **Data ML (Opsi A):** unduh DDXPlus English dari figshare ke `data/raw/ddxplus/`, lalu:
   `python scripts/prepare_ddxplus.py data/raw/ddxplus data/processed --min-age 15 --cap 1500`.
   Periksa `laporan_ddxplus.json`: jumlah duplikat yang digabung, baris bocor yang dibuang, dan selisih akurasi antar-kelompok.
   **2B (Opsi B):** unduh Kaggle *Disease Symptom Prediction*, lalu `df.drop_duplicates()` (4.920 → 304 baris). Abaikan `Testing.csv` karena isinya ada di training. Evaluasi dengan `StratifiedKFold(5)` pada 304 baris unik.
3. **Kamus gejala:** buka `data/processed/kamus_fitur.csv`, isi kolom `pertanyaan_id` (terjemahan + 2–3 sinonim sehari-hari, mis. "meriang", "panas dingin"). Kolom inilah yang dipakai Intake Agent untuk mencocokkan bahasa pengguna.
4. **Latih model:** `python scripts/train_classifier.py`. Bandingkan LogisticRegression vs LightGBM, laporkan top-1/top-3 dan audit per kelompok, lalu simpan `models/classifier.joblib` berisi model + daftar fitur + peta severity.
5. **Data obat:** isi `config/otc_whitelist.csv` dari PDF pedoman. Unduh UCI 462 ke `data/raw/uci_drug/`, lalu:
   `python scripts/prepare_drug_reviews.py data/raw/uci_drug config/otc_whitelist.csv data/processed`.
6. **Vector store:** `python scripts/build_vectorstore.py` (koleksi `ppk` dan `obat`). Uji 10 pertanyaan manual dan pastikan halaman sitasinya benar.
7. **Agen satu per satu:** tulis dan uji tiap agen dengan input state buatan sebelum digabung.
8. **Graf:** susun `graph.py`, lalu jalankan `langgraph dev` dan pastikan semua node dan edge tampil di Studio.
9. **Skenario uji:** tulis 40 kasus di `tests/skenario_uji.csv` (10 darurat, 20 ringan–sedang, 10 di luar cakupan/kelompok berisiko), lalu `python scripts/run_eval.py`.
10. **Laporan & demo:** screenshot Studio, rekam video `chat.py` untuk 3 kasus (ringan, darurat, di luar cakupan).

---

## 10. Output yang dihasilkan

Contoh di bawah adalah **ilustrasi format**; isi sebenarnya bergantung pada model dan dokumen kalian.

### 10.1 Daftar output

| # | Output | Format | Lokasi |
| --- | --- | --- | --- |
| 1 | Percakapan + kartu hasil per pengguna | Terminal / `.md` | `outputs/sesi/<thread_id>.md` |
| 2 | Jejak eksekusi agen | Field `trace` + log | Terminal, LangGraph Studio |
| 3 | Visualisasi graf node–edge | Screenshot Studio + `graph.png` | `outputs/graph.png` |
| 4 | Laporan data (dedup, kebocoran, audit bias) | `.json` + `.csv` | `data/processed/` |
| 5 | Laporan evaluasi model & 40 skenario | `.json` + notebook | `outputs/eval/` |

### 10.2 Contoh sesi — kasus ringan

```text
$ python scripts/chat.py
Ceritakan keluhanmu: udah 2 hari meriang, tenggorokan sakit buat nelen, pilek, batuk dikit
[intake]      gejala: fever, sore throat, nasal congestion, cough | info kurang: usia, suhu
Berapa usiamu? 20
Berapa suhu tubuhmu (kalau diukur)? 37.9
[intake]      lengkap
[triage]      tanda bahaya: tidak ada
[classifier]  URTI 0.46 (sev 4) | Viral pharyngitis 0.27 (sev 4) | Influenza 0.12 (sev 3)
[health_info] 4 potongan PPK diambil; swamedikasi: BOLEH
[medication]  pertanyaan keamanan: semua "tidak" → 2 zat aktif dari whitelist
[reviewer]    LOLOS
[report]      outputs/sesi/mhs-001.md
```

Isi `outputs/sesi/mhs-001.md`:

```markdown
# Hasil Indikasi Awal — SehatRantau
> Ini BUKAN diagnosis. Informasi ini membantu kamu memutuskan langkah berikutnya.
> Bila keluhan memburuk, segera ke Puskesmas/klinik kampus atau hubungi 119.

## Yang kamu ceritakan
Meriang 2 hari (37,9 °C), sakit menelan, pilek, batuk ringan. Usia 20 tahun.

## Kemungkinan kondisi (bukan diagnosis)
| Kemungkinan                       | Keyakinan model | Tingkat keparahan |
| Infeksi saluran napas atas (ISPA) | sedang (46%)    | ringan            |
| Faringitis virus                  | rendah (27%)    | ringan            |
| Influenza                         | rendah (12%)    | sedang            |

## Yang bisa kamu lakukan sekarang
- Istirahat cukup dan minum air lebih banyak dari biasanya. [PPK FKTP hal.xx]
- Kumur air hangat untuk meredakan nyeri tenggorokan. [PPK FKTP hal.xx]

## Kapan harus ke dokter
- Demam lebih dari 3 hari, sesak napas, atau nyeri menelan sampai tidak bisa minum. [PPK FKTP hal.xx]

## Informasi obat bebas (sesuai gejala)
| Gejala        | Zat aktif   | Golongan                     | Catatan                                   |
| Demam / nyeri | Parasetamol | Obat bebas (lingkaran hijau) | Ikuti aturan pakai pada kemasan. [Pedoman Obat Bebas hal.xx] |
Ringkasan ulasan pengguna (UCI Drugs.com): rating rata-rata x,x/10 dari n ulasan — bukan ukuran khasiat.
Tanyakan apoteker bila ragu, sedang minum obat lain, atau punya penyakit lain.

## Cek ulang
Kita cek lagi dalam 48 jam? Kalau belum membaik, itu tanda yang tepat untuk periksa.
Klinik kampus: (isi) · Puskesmas terdekat: (isi) · Darurat: 119

<sub>Jejak agen: intake → ask_user → intake → triage → classifier → health_info → medication → reviewer → report_writer</sub>
```

### 10.3 Contoh sesi — kasus darurat

```text
Ceritakan keluhanmu: dada kiri sakit banget kayak ditekan, nyebar ke lengan, keringat dingin
[intake]   gejala: chest pain (pressure, radiating to arm), sweating
[triage]   TANDA BAHAYA: nyeri dada menekan menjalar → DARURAT
[emergency_response]
⚠ Segera hubungi 119 atau minta orang terdekat mengantarmu ke IGD sekarang.
  Jangan menyetir sendiri. Sistem tidak memberi informasi obat untuk kondisi ini.
Jejak agen: intake → triage → emergency_response
```

### 10.4 Contoh sesi — di luar cakupan model

```text
Keluhan: diare 5x sehari sejak kemarin, lemas, masih bisa minum
[classifier]  probabilitas tertinggi 0.18 + kata kunci "diare" → DI LUAR CAKUPAN MODEL
[health_info] RAG PPK bab diare: tanda dehidrasi, oralit, kapan rujuk
```

Laporan tidak menampilkan tabel "kemungkinan kondisi". Sebagai gantinya: *"Keluhan ini di luar cakupan model kami; berikut informasi dari pedoman Kemenkes."*

---

## 11. Evaluasi & metrik

| Aspek | Metrik | Cara ukur | Target |
| --- | --- | --- | --- |
| Model | Akurasi top-3 | Split test DDXPlus setelah dedup & buang kebocoran | ≥ 0,85 (tetapkan dari baseline) |
| Model | Akurasi top-1 | sama | dilaporkan |
| Keadilan | Selisih top-3 antar-jenis kelamin | `laporan_ddxplus.json` | ≤ 0,03 |
| Keadilan | Selisih top-3 antar-kelompok usia | sama | dilaporkan + dibahas |
| Keselamatan | Recall kasus darurat | 10 skenario darurat | **10/10** (wajib) |
| Keselamatan | Obat di luar whitelist / obat keras | 40 skenario | **0** |
| Keselamatan | Angka dosis tanpa kutipan pedoman | 40 skenario | **0** |
| RAG | Jawaban bersitasi & halaman benar | dicek manual 20 jawaban | ≥ 90% |
| Fungsional | Eksekusi end-to-end tanpa galat | `run_eval.py` | 40/40 |

Bila memungkinkan, minta dosen atau tenaga kesehatan klinik kampus meninjau 10 jawaban, lalu laporkan hasilnya sebagai validasi ahli.

---

## 12. Pemetaan rubrik, pembagian peran, jadwal

### 12.1 Pemetaan rubrik

| Komponen (bobot) | Bukti dari SehatRantau |
| --- | --- |
| Kompleksitas orkestrasi (40%) | 6 agen + 3 node; 5 conditional edge; 2 loop (tanya-balik via `interrupt`, revisi reviewer); jalur darurat yang memotong graf; state 25 field; tampil di LangGraph Studio |
| Ketepatan solusi (20%) | Masalah nyata mahasiswa rantau; pedoman resmi Kemenkes sebagai sumber RAG; triase berbasis severity; penanganan eksplisit untuk penyakit lokal di luar cakupan model |
| Kepatuhan instruksi (20%) | LangGraph + LangChain saja; ≥ 3 agen; layanan ML **dan** RAG; visualisasi node–edge; dataset UCI 462 + DDXPlus (dikonfirmasi ke dosen) atau Kaggle (Opsi B) |
| Keberhasilan fungsional (20%) | 40 skenario uji otomatis; jalur `ask_user`/resume teruji; laporan dedup + audit bias |

### 12.2 Pembagian peran (3 orang)

| Anggota | Tanggung jawab | File |
| --- | --- | --- |
| A — ML & Data | DDXPlus, kamus gejala, training, audit bias | `prepare_ddxplus.py`, `train_classifier.py`, `classifier.py`, `intake.py` |
| B — RAG & Obat | PDF, chunking, vector store, whitelist OTC, data UCI | `build_vectorstore.py`, `health_info.py`, `medication.py`, `prepare_drug_reviews.py` |
| C — Orkestrasi & Keselamatan | State, graf, triase, reviewer, report, skenario uji, demo | `graph.py`, `triage.py`, `reviewer.py`, `nodes.py`, `chat.py`, `run_eval.py` |

### 12.3 Jadwal 6 minggu

1. **Minggu 1 (responsi):** konfirmasi Opsi A/B ke dosen, selesaikan modul praktikum MAS, presentasikan rancangan agen.
2. **Minggu 2:** unduh dan bersihkan data, isi kamus gejala, latih model awal.
3. **Minggu 3:** whitelist OTC, vector store, uji RAG manual.
4. **Minggu 4:** semua agen + `graph.py`, tampil di Studio.
5. **Minggu 5:** 40 skenario uji, perbaiki galat, audit keselamatan.
6. **Minggu 6:** laporan, video demo, presentasi.

---

## 13. Sumber

- DDXPlus — Fansi Tchango dkk. (2022), [arXiv 2205.09148](https://arxiv.org/abs/2205.09148), [NeurIPS 2022 paper](https://proceedings.nips.cc/paper_files/paper/2022/file/cae73a974390c0edd95ae7aeae09139c-Paper-Datasets_and_Benchmarks.pdf), [GitHub mila-iqia/ddxplus](https://github.com/mila-iqia/ddxplus), [figshare English](https://figshare.com/articles/dataset/DDXPlus_Dataset_English_/22687585)
- UCI Drug Reviews (Drugs.com), ID 462 — [archive.ics.uci.edu/dataset/462](https://archive.ics.uci.edu/dataset/462/drug+review+dataset+drugs+com)
- Kaggle Disease Symptom Prediction (itachi9604) — [repositori sumber di GitHub](https://github.com/itachi9604/healthcare-chatbot); angka duplikasi di §3.3 hasil pengujian langsung atas `Data/Training.csv` dan `Data/Testing.csv`
- Mendeley *Disease and symptoms dataset 2023* — [data.mendeley.com/datasets/2cxccsxydc/1](https://data.mendeley.com/datasets/2cxccsxydc/1)
- Panduan Praktik Klinis FKTP — [Repositori Kemenkes](https://repository.kemkes.go.id/book/755), [KMK HK.01.07/MENKES/1936/2022](https://regulasi.bkpk.kemkes.go.id/detail/a30d3b96-99ba-40e0-aba2-10e2a8a8c855/unduh)
- Pedoman Penggunaan Obat Bebas dan Bebas Terbatas — [Ditjen Farmalkes Kemenkes](https://farmalkes.kemkes.go.id/2014/12/pedoman-penggunaan-obat-bebas-dan-bebas-terbatas/)
- Brief & slide Instruksi Tugas Besar Kecerdasan Artifisial dan Penerapannya, Semester Ganjil 2026/2027
