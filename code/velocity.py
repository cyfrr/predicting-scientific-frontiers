"""Shape test (owner D217, 2026-12-09): do the velocities of concepts and of hills (concept groups) in earlier
yearly slices forecast how much of next year's research each one will hold?

Units
  concept: one concept; its count in year y = papers of y that carry it (papers with at least 4 concepts).
  hill:    a group of concepts that appear together (Louvain communities of the co-occurrence graph of the three
           years up to the cutoff, concepts seen at least --min-hill-concept times); a paper belongs to the hill
           that holds most of its concepts; its count = papers assigned to it. Groups are fixed at the cutoff and
           counted back through the earlier years with the same membership.
Share s_y = (count_y + 0.5) / N_y, so the growth of the field as a whole is taken out. Target: g = log s_{Y} - log s_{Y-1}
for scored year Y (only data up to Y-1 is used to predict).

Predictors of g
  persistence      0 (next year's share = this year's share; the baseline)
  last velocity    log s_{t} - log s_{t-1}
  mean velocity    (log s_t - log s_{t-3}) / 3
  damped velocity  half of the mean velocity
  linear           ridge regression on the history slices (log shares t..t-5, velocities, acceleration, log count, age)
  learned          gradient-boosted trees on the same features
  Both learned predictors are trained on earlier cutoffs only (t' = Y-6 .. Y-2, labels at t'+1 <= Y-1).

Measures (units with count >= --min-count at the cutoff)
  MAE of g and skill = 1 - MAE / MAE(persistence); Spearman between predicted and realised g (persistence has none);
  direction right among units that moved by more than 25% either way; riser precision: of the units with the highest
  predicted g (first 5%, 10%, 20%), the share whose share really rose by more than 25%, beside the base rate.

  python scripts/velocity.py --dataset-dir D --suffix X --field br --years 2017,2018 --out velocity_br.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

LAGS = 6


def load(dataset_dir: str, suffix: str, last_year: int):
    by_year = defaultdict(list)
    for line in gzip.open(Path(dataset_dir) / f"papers{suffix}.jsonl.gz", "rt", encoding="utf-8"):
        p = json.loads(line)
        y = str(p.get("entry_date", ""))[:4]
        if not y.isdigit() or int(y) > last_year:
            continue
        ents = {tuple(x[:2]) for x in p.get("entities", [])}
        if len(ents) < 4:
            continue
        by_year[int(y)].append(ents)
    return by_year


def concept_counts(by_year):
    return {y: Counter(e for ents in ps for e in ents) for y, ps in by_year.items()}


def hills(by_year, t, min_c, seed=0, resolution=1.0):
    import networkx as nx
    ps = [ents for y in (t - 2, t - 1, t) for ents in by_year.get(y, [])]
    df = Counter(e for ents in ps for e in ents)
    keep = {e for e, c in df.items() if c >= min_c}
    hub = {e for e, c in df.items() if c > 0.08 * max(len(ps), 1)}  # concepts in more than 8% of papers join everything
    keep -= hub
    co = Counter()
    for ents in ps:
        k = sorted(ents & keep)
        if len(k) > 40:
            continue
        for i in range(len(k)):
            for j in range(i + 1, len(k)):
                co[k[i], k[j]] += 1
    G = nx.Graph()
    G.add_nodes_from(keep)
    for (a, b), w in co.items():
        if w >= 2:
            G.add_edge(a, b, weight=w / math.sqrt(df[a] * df[b]))
    comms = nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
    member = {}
    for i, c in enumerate(sorted(comms, key=len, reverse=True)):
        if len(c) >= 3:
            for e in c:
                member[e] = i
    return member


def hill_counts(by_year, member):
    out = {}
    for y, ps in by_year.items():
        c = Counter()
        for ents in ps:
            h = Counter(member[e] for e in ents if e in member)
            if h:
                c[h.most_common(1)[0][0]] += 1
        out[y] = c
    return out


def features(counts, N, units, t):
    """History slices at cutoff t: rows per unit."""
    X = []
    for u in units:
        ls = []
        for k in range(LAGS):  # a year before the data starts repeats the earliest year (no velocity there)
            yk = t - k if (t - k) in N else ls_first
            ls.append(math.log((counts.get(yk, {}).get(u, 0) + 0.5) / N[yk]))
            ls_first = yk
        cnt = counts.get(t, {}).get(u, 0)
        first = next((k for k in range(LAGS - 1, -1, -1) if counts.get(t - k, {}).get(u, 0) > 0), 0)
        v1, v2, v3 = ls[0] - ls[1], ls[1] - ls[2], ls[2] - ls[3]
        X.append(ls + [v1, v2, v3, (ls[0] - ls[3]) / 3.0, v1 - v2, math.log1p(cnt), first, math.log(N[t] / max(N.get(t - 1, 1), 1))])
    return np.array(X, dtype=float)


def target(counts, N, units, t):
    return np.array([math.log((counts.get(t + 1, {}).get(u, 0) + 0.5) / N[t + 1]) - math.log((counts.get(t, {}).get(u, 0) + 0.5) / N[t]) for u in units])


def spearman(a, b):
    from scipy.stats import spearmanr
    if np.std(a) == 0:
        return None
    return float(spearmanr(a, b).correlation)


def measures(pred, g):
    mae = float(np.mean(np.abs(pred - g)))
    mv = np.abs(g) > math.log(1.25)
    out = {"mae": round(mae, 4), "spearman": None if spearman(pred, g) is None else round(spearman(pred, g), 3)}
    out["direction_right"] = round(float(np.mean(np.sign(pred[mv]) == np.sign(g[mv]))), 3) if mv.any() and np.any(pred != 0) else None
    order = np.argsort(-pred, kind="stable")
    rise = g > math.log(1.25)
    for q in (0.05, 0.10, 0.20):
        k = max(1, int(q * len(g)))
        out[f"risers_top{int(q * 100)}"] = round(float(rise[order[:k]].mean()), 3) if np.any(pred != 0) else None
    out["riser_base_rate"] = round(float(rise.mean()), 3)
    return out


def run_unit(counts, N, years, min_count, kind, names, train_counts_fn=None):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    res = {}
    for Y in years:
        t = Y - 1
        # training rows from earlier cutoffs; for hills the membership of each cutoff is passed by train_counts_fn
        Xtr, ytr = [], []
        for tp in range(Y - 8, Y - 1):
            if tp - 3 < min(N) or tp + 1 > t:  # three earlier slices needed for the velocities
                continue
            c_tp = counts if train_counts_fn is None else train_counts_fn(tp)
            units = [u for u, c in c_tp.get(tp, {}).items() if c >= min_count]
            if not units:
                continue
            Xtr.append(features(c_tp, N, units, tp))
            ytr.append(target(c_tp, N, units, tp))
        c_t = counts if train_counts_fn is None else train_counts_fn(t)
        units = [u for u, c in c_t.get(t, {}).items() if c >= min_count]
        if len(units) < 5:
            print(f"  {kind} {Y}: only {len(units)} units, skipped", flush=True)
            continue
        X = features(c_t, N, units, t)
        g = target(c_t, N, units, t)
        P = {"persistence": np.zeros(len(g)), "last_velocity": X[:, LAGS], "mean_velocity": X[:, LAGS + 3], "damped_velocity": 0.5 * X[:, LAGS + 3]}
        if Xtr:
            Xtr_, ytr_ = np.vstack(Xtr), np.concatenate(ytr)
            P["linear"] = Ridge(alpha=1.0).fit(Xtr_, ytr_).predict(X)
            P["learned"] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=0).fit(Xtr_, ytr_).predict(X)
        r = {"units": len(units), "train_rows": int(sum(len(y) for y in ytr)), "N_prev": N[t], "N_year": N[Y]}
        base = float(np.mean(np.abs(g)))
        for k, p in P.items():
            m = measures(p, g)
            m["skill"] = round(1 - m["mae"] / base, 3) if base else None
            r[k] = m
        best = "learned" if "learned" in P else "mean_velocity"
        o = np.argsort(-P[best])
        r["top_risers_predicted"] = [{"unit": names(units[i]), "count_prev": int(c_t[t].get(units[i], 0)), "pred_growth": round(float(math.exp(P[best][i]) - 1), 3), "real_growth": round(float(math.exp(g[i]) - 1), 3)} for i in o[:25]]
        r["top_fallers_predicted"] = [{"unit": names(units[i]), "count_prev": int(c_t[t].get(units[i], 0)), "pred_growth": round(float(math.exp(P[best][i]) - 1), 3), "real_growth": round(float(math.exp(g[i]) - 1), 3)} for i in o[::-1][:15]]
        res[str(Y)] = r
        print(f"  {kind} {Y}: units {len(units)}, train rows {r['train_rows']}", flush=True)
        for k in P:
            m = r[k]
            print(f"    {k:16s} skill {m['skill']}  spearman {m['spearman']}  direction {m['direction_right']}  risers@5/10/20% {m['risers_top5']}/{m['risers_top10']}/{m['risers_top20']} (base {m['riser_base_rate']})", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--suffix", required=True)
    ap.add_argument("--field", required=True)
    ap.add_argument("--years", default="2017,2018", help="scored years; 2019 is frozen and scored once (T6)")
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--min-hill-concept", type=int, default=15)
    ap.add_argument("--resolution", type=float, default=8.0, help="Louvain resolution of the hills; 1.0 gave only 6 to 15 hills per field (job 64857036), too few to score")
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    years = [int(y) for y in a.years.split(",")]
    by_year = load(a.dataset_dir, a.suffix, max(years))
    N = {y: len(ps) for y, ps in by_year.items()}
    print(f"{a.field}: papers per year " + ", ".join(f"{y}:{N[y]}" for y in sorted(N)), flush=True)
    ent = {}
    e = Path(a.dataset_dir) / f"entities{a.suffix}.json"
    if e.exists():
        ent = json.loads(e.read_text(encoding="utf-8"))
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from show_list import mesh_names, name
    mesh = mesh_names(a.mesh) if a.mesh else {}

    def cname(k):
        lab = ent.get(f"{k[0]}|{k[1]}")
        if isinstance(lab, str) and lab:
            return lab
        return re.sub(r"\s*\[[^\]]*\]$", "", name(list(k), mesh))

    cc = concept_counts(by_year)
    out = {"field": a.field, "N": N, "concept": run_unit(cc, N, years, a.min_count, "concept", cname)}
    hill_cache = {}

    def hc(tp):
        if tp not in hill_cache:
            member = hills(by_year, tp, a.min_hill_concept, resolution=a.resolution)
            hill_cache[tp] = (hill_counts(by_year, member), member)
        return hill_cache[tp][0]

    def hname_for(tp):
        member = hill_cache[tp][1]
        groups = defaultdict(list)
        for e_, h in member.items():
            groups[h].append(e_)
        top = {h: sorted(es, key=lambda x: -cc.get(tp, {}).get(x, 0))[:4] for h, es in groups.items()}
        return lambda h: " / ".join(cname(x) for x in top.get(h, []))

    hres = {}
    for Y in years:
        hc(Y - 1)
        hres.update(run_unit(None, N, [Y], 10, "hill", hname_for(Y - 1), train_counts_fn=hc))
    out["hill"] = hres
    Path(a.out).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
