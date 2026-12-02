"""Router LLM multi API key: bila satu key/provider kena limit atau gagal, pindah ke berikutnya.

Konfigurasi di .env:
    LLM_ROUTES=groq:qwen/qwen3.8-27b,groq:openai/gpt-oss-120b,google:gemini-2.5-flash
    GROQ_API_KEYS=key1,key2,key3        # boleh juga GROQ_API_KEY (satu key)
    GOOGLE_API_KEYS=key1                # opsional
    LLM_COOLDOWN_SECONDS=60             # key yang kena limit diistirahatkan selama ini

Urutan percobaan: untuk tiap rute (provider:model) dicoba semua key provider itu berurutan,
baru pindah ke rute berikutnya. Contoh: qwen#1 -> qwen#2 -> qwen#3 -> gpt-oss#1 -> ... -> gemini#1.
Key yang kena limit (429) / quota / server error / koneksi gagal diberi cooldown lalu dilewati;
key tidak valid (401/403) diistirahatkan 1 jam. Galat lain (mis. format output) langsung dilempar.
"""
import os
import time

PLACEHOLDER_PREFIX = "isi_"
_cooldown: dict[str, float] = {}


def _keys(provider: str) -> list[str]:
    p = provider.upper()
    raw = os.getenv(f"{p}_API_KEYS", "") + "," + os.getenv(f"{p}_API_KEY", "")
    out = []
    for k in (x.strip() for x in raw.split(",")):
        if k and not k.startswith(PLACEHOLDER_PREFIX) and k not in out:
            out.append(k)
    return out


def _routes() -> list[tuple[str, str]]:
    raw = os.getenv("LLM_ROUTES", "").strip()
    if not raw:  # kompatibel dengan konfigurasi lama (LLM_PROVIDER + LLM_MODEL)
        raw = f"{os.getenv('LLM_PROVIDER', 'groq')}:{os.getenv('LLM_MODEL', 'qwen/qwen3.8-27b')}"
    routes = []
    for item in raw.split(","):
        prov, _, model = item.strip().partition(":")
        if prov:
            routes.append((prov.strip().lower(), model.strip()))
    return routes


def _build(provider: str, model: str, key: str | None):
    if provider == "groq":
        from langchain_groq import ChatGroq
        extra = {"reasoning_format": "hidden"} if "qwen" in model.lower() else {}  # sembunyikan <think>
        return ChatGroq(model=model, api_key=key, temperature=0, max_retries=0, timeout=60, **extra)
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, google_api_key=key, temperature=0, max_retries=0)
    if provider == "ollama":
        from langchain_ollama import ChatOllama  # pip install langchain-ollama
        return ChatOllama(model=model, temperature=0)
    raise ValueError(f"Provider tidak dikenal di LLM_ROUTES: {provider}")


def _alasan_pindah(e: Exception) -> str | None:
    """Return label alasan bila galat ini layak dipindah ke key/provider lain, else None."""
    status = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
    nama = type(e).__name__.lower()
    pesan = str(e).lower()
    if status == 429 or "ratelimit" in nama or any(s in pesan for s in
                                                   ("rate limit", "rate_limit", "429", "quota", "resource_exhausted",
                                                    "tokens per", "requests per")):
        return "limit"
    if status in (401, 403) or "authentication" in nama or "permission" in nama or any(
            s in pesan for s in ("invalid api key", "api key not valid", "api_key_invalid", "401", "403")):
        return "key tidak valid"
    if (isinstance(status, int) and status >= 500) or any(s in nama for s in ("connection", "timeout",
                                                                               "internalserver", "unavailable")):
        return "server/koneksi"
    if status == 404 or "model_not_found" in pesan or "does not exist" in pesan or "decommissioned" in pesan:
        return "model tidak tersedia"
    if "tool_use_failed" in pesan or "did not call a tool" in pesan:
        return "output terstruktur gagal"  # coba rute lain untuk panggilan ini saja (tanpa cooldown)
    return None


class LLMRouter:
    def __init__(self):
        self.cooldown = float(os.getenv("LLM_COOLDOWN_SECONDS", 60))
        self.slots = []  # (label, provider, model, key)
        for prov, model in _routes():
            keys = [None] if prov == "ollama" else _keys(prov)
            for i, k in enumerate(keys, 1):
                self.slots.append((f"{prov}:{model}#{i}", prov, model, k))
        if not self.slots:
            raise RuntimeError("Belum ada API key LLM yang diisi di .env (GROQ_API_KEYS / GOOGLE_API_KEYS) "
                               "-> mode tanpa LLM")
        self._models = {}
        self.last_used = None

    def _model(self, slot):
        label, prov, model, key = slot
        if label not in self._models:
            self._models[label] = _build(prov, model, key)
        return self._models[label]

    def _run(self, fn):
        gagal = []
        now = time.time()
        aktif = [s for s in self.slots if _cooldown.get(s[0], 0) <= now]
        if not aktif:  # semua sedang cooldown -> coba yang paling cepat pulih
            aktif = sorted(self.slots, key=lambda s: _cooldown.get(s[0], 0))[:1]
        for slot in aktif:
            label = slot[0]
            try:
                hasil = fn(self._model(slot))
                if self.last_used != label:
                    print(f"[llm] memakai {label}")
                self.last_used = label
                return hasil
            except Exception as e:
                alasan = _alasan_pindah(e)
                if alasan is None:
                    raise
                if alasan != "output terstruktur gagal":
                    lama = 3600 if alasan in ("key tidak valid", "model tidak tersedia") else self.cooldown
                    _cooldown[label] = time.time() + lama
                gagal.append(f"{label} ({alasan})")
                print(f"[llm] {label} {alasan} -> pindah ke rute berikutnya")
        raise RuntimeError("Semua rute LLM gagal: " + "; ".join(gagal))

    def invoke(self, x, config=None, **kw):
        return self._run(lambda m: m.invoke(x, config=config, **kw))

    def with_structured_output(self, schema, **kw):
        return _Structured(self, schema, kw)

    def status(self) -> list[dict]:
        now = time.time()
        return [{"rute": s[0], "siap": _cooldown.get(s[0], 0) <= now,
                 "cooldown_sisa_detik": max(0, round(_cooldown.get(s[0], 0) - now))} for s in self.slots]


class _Structured:
    def __init__(self, router, schema, kw):
        self.router, self.schema, self.kw = router, schema, kw

    def invoke(self, x, config=None, **kw):
        return self.router._run(lambda m: m.with_structured_output(self.schema, **self.kw).invoke(x, config=config, **kw))
