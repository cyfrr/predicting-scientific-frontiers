import argparse
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from specific_report import label, mesh_names
ap = argparse.ArgumentParser()
for x in ('names', 'field', 'out'):
    ap.add_argument('--' + x, required=True)
ap.add_argument('--list')
ap.add_argument('--dump')
ap.add_argument('--year', type=int, default=2027)
ap.add_argument('--keep', type=int, default=30000)
ap.add_argument('--mesh')
ap.add_argument('--uat')
ap.add_argument('--expected', type=int, required=True)
ap.add_argument('--papers', required=True)
a = ap.parse_args()
assert bool(a.list) != bool(a.dump), 'give --list or --dump'
if a.list:
    raw = Path(a.list).read_bytes()
    L = json.loads(raw)
else:
    import numpy as np
    f = Path(a.dump) / f'fpdump_{a.year}'
    J, z = (json.loads(Path(f'{f}.json').read_text(encoding='utf-8')), np.load(f'{f}.npz'))
    assert J['year'] == a.year and int(z['N']) == 0 and (not len(z['M_indices'])), 'papers of the year are in the data'
    key = {int(k): v[:2] for k, v in J['keys'].items()}
    L = {'year': a.year, 'cutoff': J['L_size'], 'candidates': [{'concepts': [key[int(j)] for j in z['pool'][i] if j >= 0], 'score': round(float(z['s'][i]), 6)} for i in z['order'][:max(a.keep, J['L_size'])]]}
    raw = json.dumps(L).encode()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).with_name(f'specific_{a.field}_{a.year}.json').write_bytes(raw)
    sets = [frozenset(map(tuple, c['concepts'])) for c in L['candidates']]
    print(f"{a.field} specific: {len(z['pool']):,} in the pool, {len(sets) - len(set(sets))} repeated")
ents, mesh = (json.load(open(a.names, encoding='utf-8')), mesh_names(a.mesh) if a.mesh else {})
todo = [json.load(open(a.uat, encoding='utf-8'))] if a.uat else []
while todo:
    x = todo.pop()
    if x.get('uri'):
        mesh.setdefault(x['uri'].rsplit('/', 1)[1], x['name'])
    todo += x.get('children') or []
newest = max((json.loads(x)['entry_date'][:10] for x in gzip.open(a.papers, 'rt', encoding='utf-8')))
ix, cn, rows, bare = ({}, [], [], [])
for c in L['candidates']:
    r = []
    for k in map(tuple, c['concepts']):
        if k not in ix:
            ix[k] = len(cn)
            n = re.sub('^n:', '', str(label(k, ents, mesh))).replace('_', ' ').strip()
            if re.fullmatch('(MESH:)?[A-Z]?\\d{3,}', n):
                bare.append(f'{k[0]}|{k[1]} -> {n}')
            cn.append(n)
        r.append(ix[k])
    rows.append(r)
assert 0 < L['cutoff'] <= len(rows), 'cutoff outside the list'
out = dict(field=a.field, kind='main' if a.list else 'specific', year=L['year'], cutoff=L['cutoff'], expected=a.expected, papers_to=newest, sha256=hashlib.sha256(raw).hexdigest(), cn=cn, rows=rows)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(out, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
print(f"{a.field}: {len(rows):,} predictions, cutoff {L['cutoff']:,}, {len(cn):,} concepts, papers to {newest}, {len(bare)} shown as a bare code {bare[:8]}; {Path(a.out).stat().st_size / 1000000.0:.1f} MB")
