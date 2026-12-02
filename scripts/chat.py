"""Demo interaktif di terminal (Guide §8.3, §10.2).

Pemakaian:
    python scripts/chat.py [--thread mhs-001] [--graph-png]
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")
import argparse
import uuid

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from sehatrantau.graph import build_graph
from sehatrantau.settings import OUTPUTS_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--thread", default=f"mhs-{uuid.uuid4().hex[:6]}")
ap.add_argument("--graph-png", action="store_true", help="ekspor outputs/graph.png lalu keluar")
args = ap.parse_args()

app = build_graph(checkpointer=MemorySaver())
if args.graph_png:
    OUTPUTS_DIR.mkdir(exist_ok=True)
    (OUTPUTS_DIR / "graph.mmd").write_text(app.get_graph().draw_mermaid(), encoding="utf-8")
    try:
        (OUTPUTS_DIR / "graph.png").write_bytes(app.get_graph().draw_mermaid_png())
        print(f"Tersimpan: {OUTPUTS_DIR / 'graph.png'}")
    except Exception as e:  # draw_mermaid_png memakai layanan mermaid.ink (butuh internet)
        print(f"PNG gagal ({e}); Mermaid teks tersimpan di {OUTPUTS_DIR / 'graph.mmd'}")
    raise SystemExit

cfg = {"configurable": {"thread_id": args.thread}}
hasil = app.invoke({"user_message": input("Ceritakan keluhanmu: ")}, cfg)

while "__interrupt__" in hasil:  # pertanyaan lanjutan (intake) atau pertanyaan keamanan obat
    v = hasil["__interrupt__"][0].value
    jawab = {k: input(f"{q} ") for k, q in zip(v["kunci"], v["pertanyaan"])}
    hasil = app.invoke(Command(resume=jawab), cfg)

print("\n" + hasil["final_report"])
print(f"Jejak agen: {' → '.join(hasil.get('trace', []))}")
