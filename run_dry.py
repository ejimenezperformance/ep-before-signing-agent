"""Run the full pipeline WITHOUT an LLM (template texts). Usage:
   python run_dry.py "Freddy Peralta" "Orioles · 5 years / $125M · Nov 24, 2026" "Orioles · 5 años / $125M · 24 nov 2026" "$25M" "10-11 · 4.42 ERA"
"""
import json
import sys

from ep_signing_agent.core import data, pipeline, texts


def main(name, deal_en, deal_es, aav="", record=""):
    pid = data.find_player(name)[0]["pid"]
    r = pipeline.prepare(pid, deal_en, deal_es, aav, record)
    spec, an = pipeline.load(r["slug"])
    spec["texts"] = texts.template_texts(spec, an)
    pipeline.save_spec(spec)
    out = pipeline.render(r["slug"])
    print(json.dumps({"slug": r["slug"], "periods": r["periods"], "reference": r["reference"],
                      "all_pass": out["all_pass"], "qa": [f"{q['status']}  {q['item']}  {q['detail']}" for q in out["qa"]],
                      "files": out["files"]}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
