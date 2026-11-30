"""Write the tables in README.md and docs/RESULTS.md from results/wheel_study.json.

    python tools/docs_tables.py           # rewrite them
    python tools/docs_tables.py --check   # fail if any is out of date

A table sits between <!-- table:NAME --> and <!-- /table -->.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
DOCS = ("README.md", "docs/RESULTS.md")
TYRE = {"textbook": "Textbook tyre", "off-formula": "Other tyre"}
CASE = {"as shipped": "**as shipped**", "lat(0) = 1 not imposed": "$\\ell(0)=1$ not imposed", "never brakes straight": "never brakes straight",
        "sensor noise x2": "sensor noise ×2", "sensor noise x4": "sensor noise ×4"}


def _row(cells) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(head, rows) -> str:
    return "\n".join([_row(head), "|---|" + "---:|" * (len(head) - 1)] + [_row(r) for r in rows])


def _bold(values, fmt: str) -> list[str]:
    """Formatted values with the smallest in bold, ties included."""
    text = [fmt.format(v) for v in values]
    best = fmt.format(min(values))
    return [f"**{t}**" if t == best else t for t in text]


def _nice(name: str) -> str:
    return name.replace("m/s2", "m/s²").replace("-20", "−20")


def stops(held) -> str:
    names = list(held["textbook"]["models"])
    cols = [_bold([held[t]["models"][n]["stop_worst"] for n in names], "{:.1f} %") for t in TYRE]
    return _table(["Method", *TYRE.values()], zip(names, *cols))


def stops_full(held) -> str:
    rows = []
    for n in held["textbook"]["models"]:
        rows.append([n] + [f"{held[t]['models'][n][k + '_mean']:.1f} / {held[t]['models'][n][k + '_worst']:.1f}" for k in ("stop", "lock") for t in TYRE])
    return _table(["Model", "stop, textbook", "stop, other", "lock pressure, textbook", "lock pressure, other"], rows)


def recovery(held) -> str:
    rows = []
    for label, key, fmt in (("mean error in $\\mu(s)$", "mu", "{:.3f}"), ("mean error in $\\ell(a_y)$", "lat", "{:.3f}"), ("$K_b$ (true 40.0 N m/bar)", "kb", "{:.1f}")):
        rows.append([label] + [fmt.format(held[t]["models"]["PINN"][key]) for t in TYRE])
    return _table(["", *TYRE.values()], rows)


def cases(study) -> str:
    rows = []
    for name, es in study["cases"].items():
        m = {k: sum(e[k] for e in es) / len(es) for k in ("mu", "lat", "peak_s", "kb")}
        rows.append([CASE.get(name, name), f"{m['mu']:.3f}", f"{m['lat']:.3f}", f"{m['peak_s']:.3f}", "not learned" if name == "no wheel equation" else f"{m['kb']:.1f}"])
    return _table(["case", "$\\mu$ error", "$\\ell$ error", "peak slip (true 0.127)", "$K_b$"], rows)


def live(held) -> str:
    """Methods against a few conditions, textbook / other tyre."""
    shown = ["Nothing unusual", "Hill (0.08 rad)", "Cornering (5 m/s2)", "Faded pads (-20 %)"]
    methods = list(held["textbook"]["tracking"][shown[0]])
    cols = []
    for c in shown:
        a, b = ([held[t]["tracking"][c][m] for m in methods] for t in TYRE)
        cols.append([f"{x} / {y}" for x, y in zip(_bold(a, "{:.3f}"), _bold(b, "{:.3f}"))])
    return _table(["Method", *(c.split(" (")[0] for c in shown)], zip(methods, *cols))


def live_full(held, tyre) -> str:
    t = held[tyre]["tracking"]
    return _table(["Condition", *next(iter(t.values()))], [[_nice(c)] + _bold(list(r.values()), "{:.3f}") for c, r in t.items()])


def _control(held, tyre, key) -> list:
    rows = []
    for s, r in held[tyre]["control"].items():
        bold = _bold([v[key] if v["stopped"] else 1e9 for v in r.values()], "{:.1f} %")
        rows.append([_nice(s)] + [b if v["stopped"] else "doesn't stop" for b, v in zip(bold, r.values())])
    return rows


def control(study) -> str:
    """The textbook tyre's stops, then the random ones."""
    rand = study["random"]
    last = _bold([v["mean"] if v["stopped"] else 1e9 for v in rand.values()], "{:.1f} %")
    last = [b if v["stopped"] else "doesn't stop" for b, v in zip(last, rand.values())]
    return _table(["Stop", *rand], _control(study["held_out"], "textbook", "mean") + [[f"{rand['Supervisor']['n']} random stops", *last]])


def random(study) -> str:
    rand = study["random"]
    rows = [[label, *_bold([v[k] for v in rand.values()], "{:.1f} %")] for label, k in (("mean", "mean"), ("median", "median"), ("95th percentile", "p95"), ("worst", "worst"))]
    return _table([f"{rand['Supervisor']['n']} random stops", *rand], rows)


def control_full(held, tyre) -> str:
    rows = []
    for (s, r), mean in zip(held[tyre]["control"].items(), _control(held, tyre, "mean")):
        cells = [mean[0]]
        for m, v in zip(mean[1:], r.values()):
            cells.append(m if not v["stopped"] else f"{m} ({v['worst']:.1f}; {v['locked']:.2f} s)")
        rows.append(cells)
    return _table(["Stop", *next(iter(held[tyre]["control"].values()))], rows)


def build() -> dict[str, str]:
    study = json.loads((ROOT / "results" / "wheel_study.json").read_text())
    held = study["held_out"]
    return {"stops": stops(held), "stops_full": stops_full(held), "recovery": recovery(held), "cases": cases(study),
            "live": live(held), "live_textbook": live_full(held, "textbook"), "live_other": live_full(held, "off-formula"),
            "control": control(study), "random": random(study), "control_textbook": control_full(held, "textbook"), "control_other": control_full(held, "off-formula")}


def fill(text: str, tables: dict[str, str]) -> str:
    """Replace what sits between each pair of markers; an unclosed marker is an error."""
    pairs = r"<!-- table:(\w+) -->\n(?:(?!<!-- table:).)*?<!-- /table -->"
    new, n = re.subn(pairs, lambda m: f"<!-- table:{m[1]} -->\n{tables[m[1]]}\n<!-- /table -->", text, flags=re.S)
    if not n == text.count("<!-- table:") == text.count("<!-- /table -->"):
        raise ValueError("a table marker is not closed")
    return new


def main() -> int:
    tables, stale = build(), []
    for name in DOCS:
        path = ROOT / name
        old, new = path.read_text(), fill(path.read_text(), tables)
        if old != new:
            stale.append(name)
            if "--check" not in sys.argv:
                path.write_text(new)
    print("out of date: " + ", ".join(stale) if stale else "tables match results/wheel_study.json")
    return 1 if stale and "--check" in sys.argv else 0


if __name__ == "__main__":
    sys.exit(main())
