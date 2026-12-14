"""Data for the public results website (owner D203, 2026-12-07): one JSON per field and scored year.

For each field-year: the specific (fingerprint) list with its concepts, score, rank and the year-t papers each prediction matched
(3 of 4 concepts), the titles of those papers, unmatched predictions with whether they were studied in the next three years
(gaps that closed later or stayed open), the hand-filtered showcase rows from best_examples.py, and the concept network of the
year (most frequent concepts, each linked to its strongest partners by cosine, groups by Louvain). Spam method tags of the
Papers with Code vocabulary (diary R527) are removed everywhere.

    python scripts/site_export.py --dataset-dir $S/fix19/br --suffix _meshoakmxm --dumps $S/fpdump/br --year 2018 \
        --mesh $S/mesh/desc2018.gz --best $S/best/br_2018.tsv --field br --out $S/site/br_2018.json
"""
import argparse
import csv
import gzip
import json
import math
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from show_list import mesh_names, name  # noqa: E402

SPAM = re.compile(r"customer\s*(service|care|support)|speak to a (person|human|live)|phone number|helpline|toll.?free|"
                  r"\+?1[-\s]?8\d\d|\bhow (do|can) i\b|\bcontact\b.*\bnumber\b", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--suffix", required=True)
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--field", required=True)
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--best", default=None)
    ap.add_argument("--cap", type=int, default=6000, help="predictions kept per field-year, best ranked first")
    ap.add_argument("--max-papers", type=int, default=5, help="matched papers stored per prediction")
    ap.add_argument("--net-n", type=int, default=140)
    ap.add_argument("--net-k", type=int, default=3)
    ap.add_argument("--web-n", type=int, default=420, help="concepts in the dense map (year t-1 papers)")
    ap.add_argument("--web-k", type=int, default=6)
    ap.add_argument("--pairs", type=int, default=2500, help="most frequent year t-1 concept pairs kept for the not-predicted map")
    ap.add_argument("--missed", type=int, default=200, help="sample of year-t papers no prediction named")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = a.year
    z = np.load(Path(a.dumps) / f"fpdump_{t}.npz")
    J = json.loads((Path(a.dumps) / f"fpdump_{t}.json").read_text(encoding="utf-8"))
    keys = {int(k): tuple(v)[:2] for k, v in J["keys"].items()}
    pool = [[keys[int(j)] for j in row if j >= 0] for row in z["pool"]]
    M = sparse.csr_matrix((np.ones(len(z["M_indices"]), dtype=bool), z["M_indices"], z["M_indptr"]), shape=tuple(z["M_shape"]))
    nf, s = z["nf"], z["s"]
    F = [int(i) for i in z["order"][s[z["order"]] >= J["th"]["balanced"]]]
    nlist = len(F)
    mesh = mesh_names(a.mesh) if a.mesh else {}
    ent = {}  # "TYPE|id" -> label (thesaurus concepts such as UAT are stored by number)
    for e in [Path(a.dataset_dir) / f"entities{a.suffix}.json"]:
        if e.exists():
            ent = json.loads(e.read_text(encoding="utf-8"))
    nm = {}

    def cname(k):
        if k not in nm:
            lab = ent.get(f"{k[0]}|{k[1]}")
            nm[k] = lab if isinstance(lab, str) and lab else re.sub(r"\s*\[[^\]]*\]$", "", name(list(k), mesh))
        return nm[k]

    Fall = [i for i in F if not any(SPAM.search(cname(k)) for k in pool[i])]
    covered = {str(J["pm4"][int(c)]) for i in Fall for c in M[i].indices}  # year-t papers named by any prediction of the list
    F = Fall[:a.cap]
    want = {J["pm4"][int(c)] for i in F for c in M[i].indices[:a.max_papers]}

    # one pass over the papers: titles of matched papers, year-t network counts, later-year postings for the gaps
    titles, year_papers, year_meta, hist_papers = {}, [], [], []
    later = defaultdict(lambda: defaultdict(set))  # year -> concept -> paper indices
    nlater = Counter()
    for line in gzip.open(Path(a.dataset_dir) / f"papers{a.suffix}.jsonl.gz", "rt", encoding="utf-8"):
        p = json.loads(line)
        y = str(p.get("entry_date", ""))[:4]
        if not y.isdigit():
            continue
        y = int(y)
        ents = [tuple(x[:2]) for x in p.get("entities", [])]
        if len(set(ents)) < 4:
            continue
        if y == t:
            pid = str(p.get("pmid", p.get("id", "")))
            if pid in want:
                titles[pid] = p.get("title", "")
            year_papers.append(set(ents))
            year_meta.append((pid, p.get("title", "")))
        elif y == t - 1:
            hist_papers.append(set(ents))
        elif t < y <= t + 3:
            for e in set(ents):
                later[y][e].add(nlater[y])
            nlater[y] += 1

    def studied_later(cs):
        for y in sorted(later):
            post = later[y]
            for tri in combinations(cs, 3):
                if set.intersection(*(post.get(k, set()) for k in tri)):
                    return y
        return None

    ckey, cidx = [], {}

    def cid(k):
        if k not in cidx:
            cidx[k] = len(ckey)
            ckey.append(k)
        return cidx[k]

    preds = []
    for r, i in enumerate(F):
        cs = sorted(pool[i], key=cname)
        ids = [J["pm4"][int(c)] for c in M[i].indices[:a.max_papers]]
        d = dict(c=[cid(k) for k in cs], s=round(float(s[i]), 4), r=r + 1, n=int(nf[i]), p=ids)
        if nf[i] == 0:
            d["later"] = studied_later(cs)
        preds.append(d)

    # network of the year
    df = Counter(e for ents in year_papers for e in ents)
    hub = {e for e, c in df.items() if c > 0.08 * max(len(year_papers), 1)}
    top = [e for e, _ in df.most_common() if e not in hub and not SPAM.search(cname(e))][:a.net_n]
    ts = set(top)
    co = Counter()
    for ents in year_papers:
        for x, y in combinations(sorted(ents & ts), 2):
            co[x, y] += 1
    nb = defaultdict(list)
    for (x, y), w in co.items():
        cos = w / math.sqrt(df[x] * df[y])
        nb[x].append((cos, y, w))
        nb[y].append((cos, x, w))
    edges = {}
    for x in top:
        for cos, y, w in sorted(nb[x], reverse=True)[:a.net_k]:
            edges[tuple(sorted((x, y)))] = w
    group = {}
    try:
        import networkx as nx
        G = nx.Graph()
        G.add_nodes_from(top)
        for (x, y), w in edges.items():
            G.add_edge(x, y, weight=w)
        for g, c in enumerate(sorted(nx.community.louvain_communities(G, weight="weight", seed=7), key=len, reverse=True)):
            for x in c:
                group[x] = g
    except ImportError:
        pass
    net = dict(nodes=[dict(c=cid(x), n=df[x], g=group.get(x, 0)) for x in top],
               edges=[[cid(x), cid(y), w] for (x, y), w in edges.items()])

    # dense map from the year before (what the forecaster saw), with what the forecast and the year did to each concept and pair
    dh = Counter(e for ents in hist_papers for e in ents)
    hubh = {e for e, c in dh.items() if c > 0.08 * max(len(hist_papers), 1)}
    wtop = [e for e, _ in dh.most_common() if e not in hubh and not SPAM.search(cname(e))][:a.web_n]
    ws = set(wtop)
    coh, cot = Counter(), Counter()
    for ents in hist_papers:
        for x, y in combinations(sorted(ents & ws), 2):
            coh[x, y] += 1
    for ents in year_papers:
        for x, y in combinations(sorted(ents & ws), 2):
            cot[x, y] += 1
    pc, pp = Counter(), Counter()
    for i in F:
        ks = sorted(set(pool[i]))
        pc.update(ks)
        for x, y in combinations(ks, 2):
            if x in ws and y in ws:
                pp[x, y] += 1
    nbw = defaultdict(list)
    for (x, y), w in coh.items():
        cos = w / math.sqrt(dh[x] * dh[y])
        nbw[x].append((cos, y))
        nbw[y].append((cos, x))
    wed = set()
    for x in wtop:
        for cos, y in sorted(nbw[x], reverse=True)[:a.web_k]:
            wed.add(tuple(sorted((x, y))))
    wgroup = {}
    try:
        import networkx as nx
        G = nx.Graph()
        G.add_nodes_from(wtop)
        for x, y in wed:
            G.add_edge(x, y, weight=coh[x, y])
        for g, c in enumerate(sorted(nx.community.louvain_communities(G, weight="weight", seed=7, resolution=1.2), key=len, reverse=True)):
            for x in c:
                wgroup[x] = g
    except ImportError:
        pass
    tops = sorted(coh, key=lambda k: -coh[k])[:a.pairs]
    web = dict(nh=len(hist_papers), nt=len(year_papers), npred=len(F),
               nodes=[dict(c=cid(x), h=dh[x], n=df.get(x, 0), p=pc.get(x, 0), g=wgroup.get(x, 0)) for x in wtop],
               edges=[[cid(x), cid(y), coh[x, y], cot.get((x, y), 0), pp.get((x, y), 0)] for x, y in sorted(wed)],
               pairs=[[cid(x), cid(y), coh[x, y], cot.get((x, y), 0), pp.get((x, y), 0)] for x, y in tops])

    # papers of the year that no prediction named: share, blind-spot concepts, a sample of titles
    miss = [j for j, (pid, _) in enumerate(year_meta) if pid not in covered]
    mset = set(miss)
    dm = Counter(e for j in miss for e in year_papers[j])
    base = len(miss) / max(len(year_papers), 1)
    blind = sorted(((dm[e] / df[e], e) for e in df if df[e] >= 20 and e not in hub and not SPAM.search(cname(e))), reverse=True)[:60]
    rng = np.random.default_rng(7)
    samp = sorted(rng.choice(miss, size=min(a.missed, len(miss)), replace=False).tolist()) if miss else []
    missed = dict(n=len(miss), share=round(base, 4), covered=len(year_papers) - len(miss),
                  blind=[[cid(e), df[e], dm[e]] for _, e in blind],
                  sample=[dict(id=year_meta[j][0], title=year_meta[j][1], c=[cid(e) for e in sorted(year_papers[j], key=lambda e: -df[e])[:8]])
                          for j in samp])
    del mset

    best = []
    if a.best and Path(a.best).exists():
        with open(a.best, encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if SPAM.search(row["concepts"]):
                    continue
                best.append(dict(kind=row["kind"], k=int(row["k"]), n=int(row["n_t"]), id=row["id"], title=row["title"],
                                 concepts=row["concepts"].split("; "), next=row["grown_beyond"], pos=int(row["position"])))

    # paper lookup: every target paper of the year (4+ concepts), with the best-ranked prediction of the full list that names it
    bestr = {}
    for r, i in enumerate(Fall):
        for c in M[i].indices:
            pid = str(J["pm4"][int(c)])
            if pid not in bestr:
                bestr[pid] = (r + 1, i)
    rows = []
    for pid, title in year_meta:
        b = bestr.get(pid)
        rows.append([pid, title, b[0] if b else 0, "|".join(cname(k) for k in sorted(pool[b[1]], key=cname)) if b else ""])
    with gzip.open(Path(a.out).with_name(Path(a.out).stem + "_papers.json.gz"), "wt", encoding="utf-8") as fh:
        json.dump(dict(field=a.field, year=t, list_size=len(Fall), rows=rows), fh, ensure_ascii=False, separators=(",", ":"))
    print(f"   lookup: {len(rows)} papers, {sum(r[2] > 0 for r in rows)} predicted")

    out = dict(field=a.field, year=t, list_size=nlist, n_papers=len(year_papers), concepts=[cname(k) for k in ckey],
               preds=preds, titles=titles, net=net, best=best, web=web, missed=missed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    nm0 = sum(p["n"] > 0 for p in preds)
    closed = sum(p.get("later") is not None for p in preds if p["n"] == 0)
    print(f"== {a.field} {t}: list {nlist}, kept {len(preds)} (matched {nm0}, unmatched {len(preds) - nm0}, of which studied "
          f"within 3 years {closed}), titles {len(titles)}, net {len(top)} nodes {len(edges)} links, best {len(best)}, web {len(wtop)} nodes {len(wed)} links, "
          f"not named {len(miss)} of {len(year_papers)} papers, "
          f"{Path(a.out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
