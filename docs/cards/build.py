#!/usr/bin/env python3
"""Build every card in docs/img and the number blocks in README.md from docs/numbers.json.

    python3 docs/cards/build.py           # write docs/img/*.jpg and README.md
    python3 docs/cards/build.py --check   # fail if README.md is out of date with numbers.json

Cards are HTML templates in this folder, rendered at 1600x900 with a headless Chromium
(set BROWSER to override) and saved as JPG with ImageMagick (`convert`) or ffmpeg.
"""
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
N = json.load(open(os.path.join(ROOT, "docs", "numbers.json")))
CARDS = {"cards.html": ["hero", "fits", "speed", "setup"],
         "tables.html": ["climb", "time", "ruled"],
         "bench.html": ["bench", "loops", "speedq"]}
FOOT = '<div class="foot">'
e = html.escape


def lookup(path):
    v = N
    for k in path.split("."):
        v = v[int(k)] if k.isdigit() else v[k]
    return str(v)


def bars(items, scale, minw, grey_style):
    out = []
    for item in items:
        label, value, hi = item[0], item[1], len(item) > 2 and item[2]
        w = max(minw, round(value * scale))
        shown = f"{value}%" if grey_style == "pct" else f"{value:g}"
        if hi or grey_style == "pct":
            out.append(f'<div class="hb"><div class="l">{e(label)}</div><div class="b grn" style="width:{w}px">{shown}</div></div>')
        else:
            out.append(f'<div class="hb"><div class="l">{e(label)}</div><div class="b grey" style="width:{w}px;color:#e6ece8">{shown}</div></div>')
    return "".join(out)


def rows_bench():
    b = N["bench"]
    head = "<tr><th></th>" + "".join(f'<th class="n">{c}</th>' for c in b["columns"]) + "</tr>"
    body = "".join(f'<tr class="{"hi" if r.get("hi") else ""}"><td>{e(r["card"])}</td>'
                   + "".join(f'<td class="n">{s}</td>' for s in r["scores"]) + "</tr>" for r in b["rows"])
    return head + body


def rows_speedq():
    head = '<tr><th>Experts per word</th><th class="n">Code tok/s</th><th class="n">GSM8K</th><th class="n">HumanEval</th></tr>'
    return head + "".join(f'<tr class="{"hi" if r.get("hi") else ""}"><td>{e(r["experts"])}</td><td class="n">{r["tok_s"]}</td>'
                          f'<td class="n">{r["gsm8k"]}</td><td class="n">{r["humaneval"]}</td></tr>' for r in N["speedq"])


def rows_ruled():
    head = "<tr><th>Idea</th><th>What the phone said</th></tr>"
    return head + "".join(f'<tr><td style="width:520px">{e(a)}</td><td style="color:#cfd9d2">{e(b)}</td></tr>' for a, b in N["ruled"])


BLOCKS = {
    "rows:bench": rows_bench,
    "rows:speedq": rows_speedq,
    "rows:ruled": rows_ruled,
    "bars:loops": lambda: bars(N["loops"]["bars"], 780 / max(v[1] for v in N["loops"]["bars"]), 60, "count"),
    "bars:climb": lambda: bars(N["climb"]["bars"], 65.5, 60, "count"),
    "bars:time": lambda: bars(N["time"], 780 / max(v[1] for v in N["time"]), 60, "pct"),
}


def fill(text):
    def sub(m):
        key = m.group(1).strip()
        return BLOCKS[key]() if key in BLOCKS else lookup(key)
    return re.sub(r"\{\{([^}]+)\}\}", sub, text)


def readme_bench():
    b = N["bench"]
    lines = ["| | " + " | ".join(b["readme_columns"]) + " |", "|---" * (len(b["readme_columns"]) + 1) + "|"]
    for r in b["rows"]:
        cells = [r["readme"]] + r["scores"] + [r["tok_s"]]
        if r.get("hi"):
            cells = [f"**{c}**" for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def readme():
    path = os.path.join(ROOT, "README.md")
    text = open(path).read()
    new = re.sub(r"(<!-- numbers:bench -->\n).*?(\n<!-- /numbers:bench -->)",
                 lambda m: m.group(1) + readme_bench() + m.group(2), text, flags=re.S)
    new = re.sub(r"(<!-- n:([a-z_.0-9]+) -->).*?(<!-- /n -->)", lambda m: m.group(1) + lookup(m.group(2)) + m.group(3), new)
    return path, text, new


def render():
    browser = os.environ.get("BROWSER") or next((b for b in ("brave-browser", "chromium", "google-chrome", "chromium-browser") if shutil.which(b)), None)
    if not browser:
        sys.exit("no headless Chromium found; set BROWSER")
    tmp = tempfile.mkdtemp()
    for f in os.listdir(HERE):
        if not f.endswith((".html", ".py")):
            shutil.copy(os.path.join(HERE, f), tmp)
    for tpl, ids in CARDS.items():
        out = os.path.join(tmp, tpl)
        open(out, "w").write(fill(open(os.path.join(HERE, tpl)).read()))
        for cid in ids:
            png = os.path.join(tmp, cid + ".png")
            jpg = os.path.join(ROOT, "docs", "img", cid + ".jpg")
            subprocess.run([browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--window-size=1600,900",
                            f"--screenshot={png}", f"file://{out}#{cid}"], check=True, capture_output=True)
            if shutil.which("convert"):
                subprocess.run(["convert", png, "-quality", "90", jpg], check=True)
            else:
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", png, "-q:v", "2", jpg], check=True)
            print("card", os.path.relpath(jpg, ROOT))


def main():
    path, old, new = readme()
    if "--check" in sys.argv:
        if old != new:
            sys.exit("README.md is out of date with docs/numbers.json: run python3 docs/cards/build.py")
        print("README.md matches docs/numbers.json")
        return
    if old != new:
        open(path, "w").write(new)
        print("updated README.md")
    render()


if __name__ == "__main__":
    main()
