import argparse
import csv
import hashlib
import json
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument('--package', required=True)
ap.add_argument('--out', required=True)
a = ap.parse_args()
for f in 'br alz ph astro ml'.split():
    raw = (Path(a.package) / 'concepts/concepts' / f'{f}.csv').read_bytes()
    R = list(csv.DictReader(raw.decode('utf-8-sig').splitlines()))
    o = dict(field=f, year=2027, sha256=hashlib.sha256(raw).hexdigest(), A=sum((bool(r['rank_A']) for r in R)), B=len(R))
    for v, w, key, last in (('A', 'rising', 'rank_A', False), ('A', 'fading', 'rank_A', True), ('B', 'rising', 'rank_B_rising', False), ('B', 'fading', 'rank_B_fading', False)):
        S = sorted((r for r in R if r['call_' + v] == w), key=lambda r: int(r[key]), reverse=last)
        o[f'{v}_{w}'] = [[r['concept'], int(r['papers_2024']), int(r['papers_2025']), int(r['papers_2026'])] for r in S]
    (Path(a.out) / f'{f}_2027_concepts.json').write_text(json.dumps(o, ensure_ascii=False, separators=(',', ':')), encoding='utf-8', newline='\n')
    print(f, o['B'], o['A'], *(len(o[k]) for k in ('A_rising', 'A_fading', 'B_rising', 'B_fading')))
