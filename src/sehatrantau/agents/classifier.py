"""3. Condition Classifier — layanan AI wajib (ML) (Guide §8.4)."""
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from sehatrantau.settings import CLASSIFIER_PATH, OOS_THRESHOLD, SERIOUS_PROB

DI_LUAR_DDX = ["diare", "mencret", "bab cair", "bintik merah", "mimisan", "demam naik turun",
               "tifus", "tipes", "dbd", "demam berdarah"]


@lru_cache
def load_bundle():
    """{"model", "features", "severity"} — dibuat oleh scripts/train_classifier.py."""
    return joblib.load(CLASSIFIER_PATH)


def run(state):
    teks = (state.get("user_message", "") + " " + " ".join(state.get("free_symptoms", []))).lower()
    if not CLASSIFIER_PATH.exists():
        print(f"[classifier] {CLASSIFIER_PATH.name} belum ada -> dianggap di luar cakupan model")
        return {"top3": [], "max_severity": 5, "out_of_scope": True, "oos_alasan": "model_belum_ada",
                "trace": ["classifier"]}

    b = load_bundle()
    # Opsi B (Kaggle) sudah mencakup dengue/tifoid/diare -> bundle menyimpan daftar kata kuncinya sendiri
    kata_oos = any(k in teks for k in b.get("oos_keywords", DI_LUAR_DDX))
    model, feats, sev = b["model"], b["features"], b["severity"]
    x = pd.DataFrame([np.zeros(len(feats), dtype=np.uint8)], columns=feats)
    prof = state.get("profile", {})
    if "AGE" in x.columns:
        x["AGE"] = prof.get("usia", 20)
    if "SEX_M" in x.columns:
        x["SEX_M"] = int(prof.get("jenis_kelamin") == "M")
    for e in state.get("evidences", []):
        if e in x.columns:
            x[e] = 1
    p = model.predict_proba(x[feats])[0]
    idx = np.argsort(p)[::-1][:3]
    top3 = [{"penyakit": str(model.classes_[i]), "p": round(float(p[i]), 3),
             "severity": int(sev.get(model.classes_[i], 5))} for i in idx]
    serius = [t["severity"] for t in top3 if t["p"] >= SERIOUS_PROB]
    if not state.get("evidences"):
        alasan = "tanpa_gejala_cocok"
    elif kata_oos:
        alasan = "kata_kunci"
    elif top3[0]["p"] < OOS_THRESHOLD:
        alasan = "keyakinan_rendah"
    else:
        alasan = ""
    return {"top3": top3, "max_severity": min(serius) if serius else 5,
            "out_of_scope": bool(alasan), "oos_alasan": alasan, "trace": ["classifier"]}
