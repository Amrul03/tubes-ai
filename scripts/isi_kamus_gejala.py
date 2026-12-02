"""Isi config/kamus_gejala_id.csv dari data/processed/kamus_fitur.csv (Opsi B, Kaggle).

Pemakaian:
    python scripts/isi_kamus_gejala.py

Kolom pertanyaan_id = terjemahan + sinonim sehari-hari (dipisah " / ").
Draf awal ini disusun asisten; tim WAJIB memeriksa dan menambah sinonim.
Baris yang sudah diisi manual di config/kamus_gejala_id.csv tidak ditimpa.
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

ID = {
    "abdominal_pain": "sakit perut / nyeri perut / perut melilit",
    "abnormal_menstruation": "haid tidak teratur / menstruasi tidak normal / mens berantakan",
    "acidity": "asam lambung naik / perut perih / maag",
    "acute_liver_failure": "gagal hati akut / kerusakan hati berat",
    "altered_sensorium": "kesadaran menurun / linglung / bingung",
    "anxiety": "cemas / gelisah / khawatir berlebihan",
    "back_pain": "sakit punggung / nyeri pinggang / pegal punggung",
    "belly_pain": "sakit perut bagian tengah / nyeri di sekitar pusar",
    "blackheads": "komedo hitam / komedo",
    "bladder_discomfort": "tidak nyaman di kandung kemih / perut bawah tidak enak saat kencing",
    "blister": "lepuh / kulit melepuh / gelembung berisi cairan",
    "blood_in_sputum": "dahak berdarah / batuk darah",
    "bloody_stool": "BAB berdarah / feses berdarah / berak darah",
    "blurred_and_distorted_vision": "penglihatan kabur / mata buram / pandangan berbayang",
    "breathlessness": "sesak napas / napas pendek / ngos-ngosan",
    "brittle_nails": "kuku rapuh / kuku gampang patah",
    "bruising": "memar / lebam / biru-biru di kulit",
    "burning_micturition": "nyeri saat kencing / anyang-anyangan / kencing terasa panas",
    "chest_pain": "nyeri dada / sakit dada / dada sesak",
    "chills": "menggigil / meriang / panas dingin",
    "cold_hands_and_feets": "tangan dan kaki dingin / ujung jari dingin",
    "coma": "koma / tidak sadarkan diri",
    "congestion": "hidung tersumbat / hidung mampet / buntu / mampet",
    "constipation": "sembelit / susah BAB / sulit buang air besar",
    "continuous_feel_of_urine": "terus ingin kencing / anyang-anyangan / sering kebelet pipis",
    "continuous_sneezing": "bersin terus-menerus / bersin-bersin / bersin terus / bersin",
    "cough": "batuk / batuk-batuk",
    "cramps": "kram / otot kejang / keram",
    "dark_urine": "urine gelap / kencing berwarna teh pekat",
    "dehydration": "dehidrasi / kekurangan cairan / sangat haus dan lemas",
    "depression": "depresi / sedih berkepanjangan / murung",
    "diarrhoea": "diare / mencret / BAB cair",
    "dischromic_patches": "bercak kulit berubah warna / belang di kulit / panu",
    "distention_of_abdomen": "perut membesar / perut kembung / perut buncit mendadak",
    "dizziness": "pusing / kepala berputar / kliyengan",
    "drying_and_tingling_lips": "bibir kering dan kesemutan / bibir pecah-pecah",
    "enlarged_thyroid": "pembesaran tiroid / benjolan di leher depan / gondok",
    "excessive_hunger": "sangat lapar / cepat lapar / lapar terus",
    "extra_marital_contacts": "hubungan seksual berisiko / berganti pasangan",
    "family_history": "riwayat penyakit keluarga / keturunan",
    "fast_heart_rate": "jantung berdebar cepat / detak jantung cepat / deg-degan",
    "fatigue": "kelelahan / capek / lemas",
    "fluid_overload": "penumpukan cairan / bengkak karena cairan",
    "foul_smell_of_urine": "kencing berbau tidak sedap / urine bau menyengat",
    "headache": "sakit kepala / pusing kepala / kepala nyut-nyutan",
    "high_fever": "demam tinggi / panas tinggi / badan panas sekali",
    "hip_joint_pain": "nyeri sendi panggul / sakit pinggul",
    "history_of_alcohol_consumption": "riwayat minum alkohol / sering minum miras",
    "increased_appetite": "nafsu makan meningkat / makan banyak",
    "indigestion": "gangguan pencernaan / begah / perut tidak enak setelah makan",
    "inflammatory_nails": "kuku meradang / sekitar kuku bengkak merah",
    "internal_itching": "gatal di dalam / gatal di area kemaluan",
    "irregular_sugar_level": "gula darah tidak stabil / gula darah naik turun",
    "irritability": "mudah marah / mudah tersinggung / sensitif",
    "irritation_in_anus": "iritasi dubur / gatal di anus / perih di anus",
    "itching": "gatal / gatal-gatal / kulit gatal",
    "joint_pain": "nyeri sendi / sendi sakit / linu",
    "knee_pain": "nyeri lutut / lutut sakit",
    "lack_of_concentration": "sulit konsentrasi / susah fokus",
    "lethargy": "lesu / tidak bertenaga / malas bergerak",
    "loss_of_appetite": "nafsu makan hilang / tidak nafsu makan / malas makan / nafsu makan menurun / nafsu makan turun / nafsu makan berkurang",
    "loss_of_balance": "kehilangan keseimbangan / sempoyongan / mudah jatuh",
    "loss_of_smell": "hilang penciuman / tidak bisa mencium bau / anosmia",
    "malaise": "tidak enak badan / badan lemas / meriang",
    "mild_fever": "demam ringan / sumeng / agak panas / demam",
    "mood_swings": "suasana hati berubah-ubah / mood naik turun",
    "movement_stiffness": "kaku saat bergerak / badan kaku",
    "mucoid_sputum": "dahak berlendir / batuk berdahak kental",
    "muscle_pain": "nyeri otot / pegal-pegal / badan sakit semua",
    "muscle_wasting": "otot mengecil / otot menyusut",
    "muscle_weakness": "otot lemah / lemas otot",
    "nausea": "mual / eneg / ingin muntah",
    "neck_pain": "nyeri leher / leher sakit / tengkuk pegal",
    "nodal_skin_eruptions": "benjolan di kulit / bintil-bintil di kulit",
    "obesity": "obesitas / kegemukan / berat badan berlebih",
    "pain_behind_the_eyes": "nyeri di belakang mata / mata terasa ditekan",
    "pain_during_bowel_movements": "nyeri saat BAB / sakit waktu buang air besar",
    "pain_in_anal_region": "nyeri di dubur / sakit di anus",
    "painful_walking": "nyeri saat berjalan / sakit waktu jalan",
    "palpitations": "jantung berdebar / dada berdebar-debar / deg-degan",
    "passage_of_gases": "sering buang angin / kentut terus / perut bergas",
    "patches_in_throat": "bercak di tenggorokan / bintik putih di tenggorokan",
    "phlegm": "dahak / berdahak / riak",
    "polyuria": "sering kencing / kencing banyak / sering pipis",
    "prominent_veins_on_calf": "urat menonjol di betis / pembuluh darah betis terlihat",
    "puffy_face_and_eyes": "wajah dan mata bengkak / muka sembab",
    "pus_filled_pimples": "jerawat bernanah / jerawat meradang",
    "receiving_blood_transfusion": "pernah transfusi darah",
    "receiving_unsterile_injections": "pernah disuntik jarum tidak steril / tato atau tindik tidak steril",
    "red_sore_around_nose": "luka merah di sekitar hidung / koreng di hidung",
    "red_spots_over_body": "bintik merah di badan / ruam merah di seluruh tubuh",
    "redness_of_eyes": "mata merah / belekan",
    "restlessness": "gelisah / tidak bisa tenang / resah",
    "runny_nose": "pilek / hidung meler / ingusan",
    "rusty_sputum": "dahak berwarna karat / dahak kecokelatan",
    "scurring": "kulit bersisik / kulit mengelupas berkerak",
    "shivering": "menggigil / gemetar kedinginan",
    "silver_like_dusting": "sisik keperakan di kulit / kulit bersisik putih",
    "sinus_pressure": "tekanan di sinus / nyeri di pipi dan dahi / hidung terasa penuh",
    "skin_peeling": "kulit mengelupas / kulit terkelupas",
    "skin_rash": "ruam kulit / bintik merah / biduran",
    "slurred_speech": "bicara pelo / bicara cadel mendadak / bicara tidak jelas",
    "small_dents_in_nails": "lekukan kecil di kuku / kuku bopeng",
    "spinning_movements": "kepala berputar / vertigo / dunia terasa berputar",
    "spotting_urination": "bercak darah saat kencing / kencing sedikit-sedikit",
    "stiff_neck": "leher kaku / kaku kuduk / leher susah ditekuk",
    "stomach_bleeding": "perdarahan lambung / muntah darah / BAB hitam",
    "stomach_pain": "sakit lambung / nyeri ulu hati / perut perih",
    "sunken_eyes": "mata cekung",
    "sweating": "berkeringat / keringat dingin / keringat berlebih",
    "swelled_lymph_nodes": "kelenjar getah bening bengkak / benjolan di leher atau ketiak",
    "swelling_joints": "sendi bengkak / bengkak di sendi",
    "swelling_of_stomach": "perut bengkak / perut membesar",
    "swollen_blood_vessels": "pembuluh darah bengkak / urat bengkak",
    "swollen_extremeties": "tangan atau kaki bengkak / anggota badan bengkak",
    "swollen_legs": "kaki bengkak / tungkai bengkak",
    "throat_irritation": "tenggorokan gatal / tenggorokan sakit / radang tenggorokan / sakit tenggorokan / sakit menelan",
    "toxic_look_(typhos)": "tampak sangat sakit dan lemas / wajah pucat lesu",
    "ulcers_on_tongue": "sariawan di lidah / luka di lidah",
    "unsteadiness": "goyah / tidak stabil saat berdiri / limbung",
    "visual_disturbances": "gangguan penglihatan / mata berkunang-kunang",
    "vomiting": "muntah / muntah-muntah / jackpot",
    "watering_from_eyes": "mata berair / air mata keluar terus",
    "weakness_in_limbs": "lemah di tangan dan kaki / anggota badan lemas",
    "weakness_of_one_body_side": "lemah separuh badan / lumpuh sebelah",
    "weight_gain": "berat badan naik / bertambah gemuk",
    "weight_loss": "berat badan turun / makin kurus",
    "yellow_crust_ooze": "keropeng kuning bernanah / luka berkerak kuning",
    "yellow_urine": "kencing kuning pekat / urine kuning gelap",
    "yellowing_of_eyes": "mata kuning / bagian putih mata menguning",
    "yellowish_skin": "kulit kuning / kulit menguning",
}

kamus = pd.read_csv(ROOT / "data/processed/kamus_fitur.csv", dtype=str).fillna("")
lama_path = ROOT / "config/kamus_gejala_id.csv"
lama = pd.read_csv(lama_path, dtype=str).fillna("") if lama_path.exists() else pd.DataFrame(columns=["kode", "pertanyaan_id"])
manual = {k: v for k, v in zip(lama["kode"], lama["pertanyaan_id"]) if v}

kamus["pertanyaan_id"] = [manual.get(k) or ID.get(k, "") for k in kamus["kode"]]
kosong = kamus.loc[kamus["pertanyaan_id"] == "", "kode"].tolist()
kamus.to_csv(lama_path, index=False)
print(f"{len(kamus) - len(kosong)}/{len(kamus)} gejala terisi -> {lama_path}")
if kosong:
    print("Belum ada terjemahan (isi manual):", kosong)
