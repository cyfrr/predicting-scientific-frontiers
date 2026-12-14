"""Compact website data for the growth-and-gaps section (owner D218) from growth/<field>.json (2017 to 2019, measured)
and growth/<field>_2025.json (the 2025 forecast with what really happened in 2025).

Measured numbers use the held-out years 2018 and 2019 (combination weight chosen on the previous year) and average them.
  python scripts/site_growth.py --dir $S/growth --out $S/growth/site_growth.json
"""
import argparse
import json
from pathlib import Path

FIELDS = ["br", "alz", "ph", "astro", "ml"]


def avg(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--show", type=int, default=10)
    ap.add_argument("--year", type=int, default=2025, help="year whose forecast rows are shown (2017 to 2019 come from <field>.json)")
    a = ap.parse_args()
    d = Path(a.dir)
    out = {}
    for f in FIELDS:
        m = d / f"{f}.json"
        if not m.exists():
            continue
        M = json.loads(m.read_text(encoding="utf-8"))["years"]
        meas = {}
        for k in ("concept", "hill", "pair"):
            rows = [M[y][k]["combined"] for y in ("2018", "2019") if y in M and k in M[y]]
            if not rows:
                continue
            meas[k] = {x: avg([r[x] for r in rows]) for x in ("spearman", "risers_top10", "riser_base", "fallers_bottom10", "faller_base", "direction")}
        rec = {"measured": meas}
        p = d / f"{f}_2025b.json" if a.year == 2025 else m
        if not p.exists():
            p = d / f"{f}_2025.json"
        rec["year"] = a.year
        if p.exists():
            Y = json.loads(p.read_text(encoding="utf-8"))["years"].get(str(a.year), {})
            for k in ("concept", "hill", "pair"):
                if k in Y:
                    rec[k] = {"risers": [[r["unit"], r["count_prev"], r["real_change"]] for r in Y[k]["risers"][:a.show]],
                              "fallers": [[r["unit"], r["count_prev"], r["real_change"]] for r in Y[k]["fallers"][:a.show]]}
        out[f] = rec
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("wrote", a.out, len(json.dumps(out)), "bytes")


if __name__ == "__main__":
    main()
