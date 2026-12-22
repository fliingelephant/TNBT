"""Generate the self-contained local results viewer from measured bench reports."""
import argparse
import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("reports", nargs="+", metavar="LABEL=PATH")
parser.add_argument("--out", required=True, type=Path)
args = parser.parse_args()
runs = {}
for item in args.reports:
    label, path = item.split("=", 1)
    result = json.loads(Path(path).read_text())
    for c in result["cases"]:
        if len(c["cumulative_flops"]) != c["samples"]:
            raise ValueError(f"Missing cumulative work for {c['case']}")
        runs.setdefault(label, {})[c["case"]] = c
data = dict(runs=runs, checks=json.loads((HERE.parent/"sources.json").read_text()), info={})
for f in (HERE.parent/"cases").glob("*.json"):
    d = json.loads(f.read_text())
    data["info"][d["id"]] = {k: d[k] for k in ("title", "ranked", "task", "unit", "budget", "dt_out", "t_max")}
font = base64.b64encode((HERE/"Geist.woff2").read_bytes()).decode()
js = (HERE/"report.js").read_text().replace("__DATA__",json.dumps(data,ensure_ascii=False,allow_nan=False).replace("<","\\u003c"))
html = (HERE/"index.html").read_text().replace("__FONT__",font).replace("__SCRIPT__",js)
args.out.write_text(html + "<!-- Geist font license\n" + (HERE/"OFL.md").read_text()+"\n-->\n")
print(args.out)
