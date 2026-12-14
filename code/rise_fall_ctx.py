"""Rise and fall flags from the hypergraph, not only from each concept's own past (owner D245, 2026-12-10).

The current flags (scripts/takeoff.py, kept as the comparison) rank concepts by a ridge model on ONE concept's own
share history. Here each concept also gets features from the hypergraph around it at the cutoff t, all from papers up
to t:

  neighbourhood momentum  recent growth of the concepts it appears with, 1, 2 and 3 steps of a random walk on the
                          cosine-weighted co-occurrence graph (growth_net.Net), 1-year and 3-year
  embedding               mean recent growth of its 10 nearest concepts in a NetMF walk embedding, and closeness to
                          the fastest-growing 5% of concepts
  new combinations        share of its papers in year t that join it to a concept it had not appeared with in the
                          three years before; new partners per partner
  rising company          share of its papers in year t that also carry a concept in the fastest-growing tenth
  links                   degree and its growth, weighted degree, mean size of its papers (hyperedge size)
  bridging                share of its papers that touch another research area, spread of its links over areas
                          (participation), and the recent growth of its own area (Louvain areas of the last 3 years)

Models, each trained only on earlier cutoffs (t-8 .. t-1, labels up to t), flags = top and bottom tenth of concepts
with at least --min-count papers:
  history          ridge on the history slices (the current model)
  context          ridge on the hypergraph features alone
  history+context  ridge on both
  boosted          gradient-boosted trees on both (lets the parts interact)
Measures per forecast year and pooled 2017-2019: flagged rising that grew (and grew 25%+), flagged fading that shrank
(and lost 20%+), base rates, Spearman, and the share of flags that only reverse last year's move.

  python scripts/rise_fall_ctx.py --dataset-dir D --suffix X --field br --first 2015 --last 2025 --out rf_br.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).parent))
from velocity import concept_counts, features, hill_counts, hills, load, target  # noqa: E402
from growth_net import Net  # noqa: E402

T0 = time.time()
CTX = ["walk 1 step", "walk 2 steps", "walk 3 steps", "walk 3-year", "embedding neighbours", "closeness to fastest",
       "new-partner papers", "new partners per partner", "rising company", "log degree", "degree growth",
       "log weighted degree", "log paper size", "bridging share", "participation", "own area growth"]


def log(m):
    print(f"  [{time.time() - T0:6.0f} s] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--suffix", required=True)
    ap.add_argument("--field", required=True)
    ap.add_argument("--first", type=int, default=2015)
    ap.add_argument("--last", type=int, default=2025)
    ap.add_argument("--min-count", type=int, default=8)
    ap.add_argument("--flag", type=float, default=0.10)
    ap.add_argument("--within", type=int, default=5, help="D250: span (years) of the one-measure 'came true within' test")
    ap.add_argument("--resolution", type=float, default=8.0)
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--keep", type=int, default=400)
    ap.add_argument("--horizon", type=int, default=1, help="D248: forecast the mean share over the next H years (1 = next year)")
    ap.add_argument("--watch", default="federated learning,aducanumab", help="print the rank of these concepts at every cutoff")
    ap.add_argument("--dump-all", default=None, help="owner 2026-12-14 (funding lag): write every eligible concept with its yearly counts, "
                    "the cutoffs where it was eligible, and its first rising flag under history and history+context")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from scipy.stats import spearmanr
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    by_year = load(a.dataset_dir, a.suffix, a.last)
    by_year = {y: v for y, v in by_year.items() if y >= a.first - 12}
    N = {y: len(p) for y, p in by_year.items()}
    cc = concept_counts(by_year)
    years = sorted(N)
    log(f"{a.field}: years {years[0]}-{years[-1]}, papers " + ", ".join(f"{y}:{N[y]}" for y in years))
    net = Net(by_year, cc, N, years)
    import re
    ent = {}
    e = Path(a.dataset_dir) / f"entities{a.suffix}.json"
    if e.exists():
        ent = json.loads(e.read_text(encoding="utf-8"))
    from show_list import mesh_names, name
    mesh = mesh_names(a.mesh) if a.mesh else {}

    def cname(k):
        lab = ent.get(f"{k[0]}|{k[1]}")
        return lab if isinstance(lab, str) and lab else re.sub(r"\s*\[[^\]]*\]$", "", name(list(k), mesh))
    rises, fades = {}, {}
    XR = {}
    allu = {}
    cache = {}

    def ctx(t, units):
        """Hypergraph features of each unit at cutoff t."""
        if t not in cache:
            g = net.graph(t)
            gp = net.graph(t - 1) if (t - 1) in N else g
            nn_mom, front = net.emb(t)
            A = net.inc(t).tocsr()
            df = net.df(t)
            # partners seen with each concept in the three years before t
            seen = None
            for y in (t - 3, t - 2, t - 1):
                if y in N:
                    W = (net.graph(y)["W"] > 0).astype(np.float32)
                    seen = W if seen is None else seen.maximum(W)
            Wt = (g["W"] > 0).astype(np.float32).tocsr()
            if seen is None:
                seen = sparse.csr_matrix(Wt.shape, dtype=np.float32)
            newp = Wt - Wt.multiply(seen)  # partners at t not seen before
            newp.eliminate_zeros()
            npp = np.asarray(newp.sum(1)).ravel() / np.maximum(np.asarray(Wt.sum(1)).ravel(), 1.0)
            # papers of t holding a new pair for concept u: for paper i, concepts j of i with newp[u, j]
            K = (A @ newp).tocsr()  # paper x concept: number of the paper's concepts new to that concept
            K = K.multiply(A)  # only where the concept is in the paper
            newpap = np.asarray((K > 0).sum(0)).ravel() / np.maximum(df, 1.0)
            v1 = g["v1"]
            ok = df >= a.min_count
            thr = np.quantile(v1[ok], 0.9) if ok.any() else np.inf
            rising = ((v1 >= thr) & ok).astype(np.float32)
            R = A @ rising  # rising concepts per paper
            Rm = A.multiply(R[:, None]).tocsc()  # per (paper, concept): rising concepts in the paper
            selfr = A.multiply(rising[None, :]).tocsc()
            comp = (Rm - selfr)
            rc = np.asarray((comp > 0).sum(0)).ravel() / np.maximum(df, 1.0)
            sz = np.asarray(A.sum(1)).ravel()
            msz = (A.T @ sz) / np.maximum(df, 1.0)
            degg = np.log((g["deg"] + 1.0) / (gp["deg"] + 1.0))
            member = hills(by_year, t, 20, resolution=a.resolution)
            nh = (max(member.values()) + 1) if member else 1
            if member:
                br = net.bridge(t, member, nh)
                bshare, part = br["bshare"], br["part"]
                hc = hill_counts({y: by_year[y] for y in (t - 1, t) if y in by_year}, member)
                hv = np.zeros(nh)
                for h in range(nh):
                    c0, c1 = hc.get(t, {}).get(h, 0), hc.get(t - 1, {}).get(h, 0)
                    hv[h] = math.log((c0 + 0.5) / N[t]) - math.log((c1 + 0.5) / N.get(t - 1, N[t]))
                area = np.zeros(net.n)
                for e, h in member.items():
                    j = net.idx.get(e)
                    if j is not None:
                        area[j] = hv[h]
            else:
                bshare = part = area = np.zeros(net.n)
            M = np.column_stack([g["m1"], g["m2"], g["m3"], g["mv3"], nn_mom, front, newpap, npp, rc,
                                 np.log1p(g["deg"]), degg, np.log1p(g["wdeg"]), np.log(np.maximum(msz, 1.0)), bshare, part, area])
            cache[t] = M
            log(f"context {t}: {len(member)} concepts in {nh} areas")
        M = cache[t]
        return M[[net.idx[u] for u in units]]

    def rows(t):
        units = [u for u, v in cc.get(t, {}).items() if v >= a.min_count and u in net.idx]
        return units, features(cc, N, units, t), ctx(t, units)

    H = a.horizon

    def tgt(units, t):
        """D248: log of the mean share over t+1..t+H minus log share at t (H = 1: the one-year target)."""
        if H == 1:
            return target(cc, N, units, t)
        ys_ = [y for y in range(t + 1, t + H + 1)]
        return np.array([math.log(np.mean([(cc.get(y, {}).get(u, 0) + 0.5) / N[y] for y in ys_]))
                         - math.log((cc.get(t, {}).get(u, 0) + 0.5) / N[t]) for u in units])

    def window(units, t):
        """Counts in the window: took off (max >= 3x the cutoff count), fell to half (min <= half)."""
        c0 = np.array([cc.get(t, {}).get(u, 0) for u in units], float)
        W = np.array([[cc.get(y, {}).get(u, 0) for y in range(t + 1, t + H + 1)] for u in units], float)
        return (W.max(1) >= 3 * np.maximum(c0, 1)), (W.min(1) <= 0.5 * c0)

    def within(units, t):
        """D250: one measure over a span: did the concept go the flagged way in ANY year of t+1..t+W (W = --within, capped
        at the last data year)? Share above / 25% above the cutoff share (rising), below / 20% below (fading)."""
        ys_ = [y for y in range(t + 1, min(t + a.within, max(N)) + 1)]
        s0 = np.array([(cc.get(t, {}).get(u, 0) + 0.5) / N[t] for u in units])
        S = np.array([[(cc.get(y, {}).get(u, 0) + 0.5) / N[y] for y in ys_] for u in units])
        hi, lo = S.max(1) / s0, S.min(1) / s0
        # X255 (owner 2026-12-14, check added AFTER seeing the flag-year dip, R643): the same test against the mean smoothed
        # share of t-3..t-1 instead of the share at t; "dip" = share at t below that mean
        sp_ = np.array([[(cc.get(y, {}).get(u, 0) + 0.5) / N[y] for y in (t - 3, t - 2, t - 1) if y in N] for u in units])
        pre_ = sp_.mean(1) if sp_.size else s0
        hp = S.max(1) / pre_
        return {"w_up": hi > 1, "w_up25": hi >= 1.25, "w_down": lo < 1, "w_down20": lo <= 0.8,
                "p_up25": hp >= 1.25, "dip": s0 < pre_}

    watch = [w.strip().lower() for w in a.watch.split(",") if w.strip()]
    rcache = {}

    def R(t):
        if t not in rcache:
            rcache[t] = rows(t)
        return rcache[t]

    MODELS = ("history", "context", "history+context", "boosted")
    acc = []
    for t in range(a.first, a.last - H + 1):
        Xs = {m: [] for m in MODELS}
        ys = []
        for tp in range(t - 8, t):
            # D248: for windows over one year, training may start one year into the data (earlier lags repeat the first year)
            if tp - (3 if H == 1 else 1) < min(N) or tp + H > t:
                continue
            u, Xh, Xc = R(tp)
            if not u:
                continue
            ys.append(tgt(u, tp))
            Xs["history"].append(Xh)
            Xs["context"].append(Xc)
            Xs["history+context"].append(np.hstack([Xh, Xc]))
            Xs["boosted"].append(np.hstack([Xh, Xc]))
        if not ys:
            continue
        y = np.concatenate(ys)
        units, Xh, Xc = R(t)
        g = tgt(units, t)
        took, half = window(units, t)
        Wn = within(units, t)
        if 2016 <= t <= 2018:
            for k_ in ("w_up25", "p_up25", "dip"):
                XR.setdefault("base", {}).setdefault(k_, []).append(np.asarray(Wn[k_]))
        c0 = np.array([cc.get(t, {}).get(u, 0) / N[t] for u in units])
        c1 = np.array([cc.get(t - 1, {}).get(u, 0) / max(N.get(t - 1, 1), 1) for u in units])
        rose_last = c0 > c1
        k = max(1, int(len(units) * a.flag))
        r = {"cutoff": t, "forecast_for": t + 1, "window": f"{t + 1}-{t + H}", "units": len(units), "flagged": k,
             "took_base": round(float(took.mean()), 3), "half_base": round(float(half.mean()), 3),
             "up_base": round(float((g > 0).mean()), 3), "down_base": round(float((g < 0).mean()), 3),
             "up25_base": round(float((g > math.log(1.25)).mean()), 3), "down20_base": round(float((g < math.log(0.8)).mean()), 3),
             **{k + "_base": round(float(v.mean()), 3) for k, v in Wn.items()}}
        for m in MODELS:
            X = np.vstack(Xs[m])
            if m == "boosted":
                mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
                                                    l2_regularization=1.0, random_state=0).fit(X, y)
                Xt = np.hstack([Xh, Xc])
            else:
                mdl = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X, y)
                Xt = {"history": Xh, "context": Xc, "history+context": np.hstack([Xh, Xc])}[m]
            pred = mdl.predict(Xt)
            o = np.argsort(-pred, kind="stable")
            top, bot = o[:k], o[-k:]
            if 2016 <= t <= 2018 and m in ("history", "history+context"):
                for k_ in ("w_up25", "p_up25", "dip"):
                    XR.setdefault(m, {}).setdefault(k_, []).append(np.asarray(Wn[k_])[top])
            r[m] = {"spearman": round(float(spearmanr(pred, g).correlation), 3),
                    "up": round(float((g[top] > 0).mean()), 3), "up25": round(float((g[top] > math.log(1.25)).mean()), 3),
                    "down": round(float((g[bot] < 0).mean()), 3), "down20": round(float((g[bot] < math.log(0.8)).mean()), 3),
                    "up_reversal": round(float((~rose_last[top]).mean()), 3), "down_reversal": round(float(rose_last[bot].mean()), 3),
                    "took": round(float(took[top].mean()), 3), "half": round(float(half[bot].mean()), 3),
                    **{k: round(float(v[top if "up" in k else bot].mean()), 3) for k, v in Wn.items()}}
            if watch and m in ("history", "history+context"):
                for wi, u in enumerate(units):
                    if cname(u).lower() in watch:
                        rk = int(np.where(o == wi)[0][0]) + 1
                        print(f"  WATCH {cname(u)} | {m} | cutoff {t} | rank {rk} of {len(units)} (top {100 * rk / len(units):.1f}%) | n {cc.get(t, {}).get(u, 0)}", flush=True)
            if a.dump_all and m in ("history", "history+context"):
                topset = set(int(i) for i in top)
                rkpos = np.empty(len(units), dtype=int)
                rkpos[o] = np.arange(1, len(units) + 1)
                for wi, u in enumerate(units):
                    kk = "|".join(map(str, u))
                    d = allu.setdefault(kk, {"concept": cname(u), "eligible": [], "flag_up": {},
                                             "counts": {yy: cc.get(yy, {}).get(u, 0) for yy in years}})
                    if t not in d["eligible"]:
                        d["eligible"].append(t)
                    if wi in topset and m not in d["flag_up"]:
                        d["flag_up"][m] = t
                    # D279: rank at every cutoff and the paper's within-5-years test, for picking the stated misses
                    d.setdefault("rank", {}).setdefault(m, {})[t] = int(rkpos[wi])
                d_of = len(units)
                for wi, u in enumerate(units):
                    allu["|".join(map(str, u))].setdefault("of", {})[t] = d_of
            if m in ("history", "history+context"):
                # D246/D248: flags of both versions are kept as examples (earliest flag of each concept)
                for side, idx, store in (("up", top, rises), ("down", bot[::-1], fades)):
                    for rank, i in enumerate(idx, 1):
                        u = units[i]
                        sh = {yy: cc.get(yy, {}).get(u, 0) / N[yy] for yy in years}
                        if sh[t] <= 0:
                            continue
                        c = {"concept": cname(u), "key": "|".join(map(str, u)), "flag_year": t, "rank": rank, "of": len(units),
                             "count_at_flag": cc.get(t, {}).get(u, 0), "counts": {yy: cc.get(yy, {}).get(u, 0) for yy in years},
                             "rose_last": bool(rose_last[i]), "version": m,
                             "share_multiple": {f"x{d}": round(sh[t + d] / sh[t], 2) for d in (1, 2, 3, 4, 5, 6) if (t + d) in sh}}
                        after = [yy for yy in years if yy > t]
                        c["peak_multiple"] = round(max((sh[yy] / sh[t] for yy in after), default=0), 2)
                        if c["key"] not in store or store[c["key"]]["flag_year"] > t or (store[c["key"]]["flag_year"] == t and m == "history+context"):
                            store[c["key"]] = c
                coef = mdl[-1].coef_[-len(CTX):]
                r["ctx_coef"] = {n: round(float(c), 4) for n, c in zip(CTX, coef)}
        acc.append(r)
        log(f"cutoff {t} -> {t + 1}: n {len(units)} | " + " | ".join(
            f"{m} up {r[m]['up']} dn {r[m]['down']} dn20 {r[m]['down20']} sp {r[m]['spearman']}" for m in MODELS)
            + f" | base up {r['up_base']} dn {r['down_base']} dn20 {r['down20_base']}")
    # X255 table: flags of cutoffs 2016-2018 pooled (the paper's figures), hit rate and base rate under both baselines
    if XR:
        rng_ = np.random.default_rng(0)
        print("\nX255 rising flags, cutoffs 2016-2018 pooled: original rule (vs share at t) and pre-flag baseline (vs mean t-3..t-1)", flush=True)
        B = {k: np.concatenate(XR["base"][k]) for k in ("w_up25", "p_up25", "dip")}
        for m in ("history", "history+context"):
            T = {k: np.concatenate(XR[m][k]) for k in ("w_up25", "p_up25", "dip")}
            cells = []
            for k in ("w_up25", "p_up25"):
                h, b_ = T[k].astype(float), B[k].astype(float)
                bs = [(h[rng_.integers(0, len(h), len(h))].mean(), b_[rng_.integers(0, len(b_), len(b_))].mean()) for _ in range(2000)]
                hb, bb = np.array([x for x, _ in bs]), np.array([y for _, y in bs])
                cells.append(f"{k}: hit {h.mean():.3f} [{np.quantile(hb, .025):.3f}, {np.quantile(hb, .975):.3f}] base {b_.mean():.3f} [{np.quantile(bb, .025):.3f}, {np.quantile(bb, .975):.3f}] "
                             f"lift {h.mean() - b_.mean():+.3f} [{np.quantile(hb - bb, .025):+.3f}, {np.quantile(hb - bb, .975):+.3f}]")
            print(f"  {m:16s} flags n {len(T['w_up25'])} (all concepts n {len(B['w_up25'])}) | " + " | ".join(cells) +
                  f" | in a dip at t: flags {T['dip'].mean():.3f}, all {B['dip'].mean():.3f}", flush=True)
    out = {"field": a.field, "horizon": H, "N": N, "accuracy": acc}
    print(f"\nSUMMARY horizon {H}: cutoffs 2016-2018 (windows from 2017; mean over cutoffs)", flush=True)
    pre = [r for r in acc if 2017 <= r["forecast_for"] <= 2019]
    summ = {}
    for m in MODELS:
        summ[m] = {k: round(float(np.mean([r[m][k] for r in pre])), 3) for k in ("up", "up25", "down", "down20", "spearman", "up_reversal", "down_reversal", "took", "half")}
        print(f"  {m:16s} " + "  ".join(f"{k} {v:.3f}" for k, v in summ[m].items()), flush=True)
    summ["base"] = {k: round(float(np.mean([r[k] for r in pre])), 3) for k in ("up_base", "up25_base", "down_base", "down20_base", "took_base", "half_base")}
    print("  base             " + "  ".join(f"{k} {v:.3f}" for k, v in summ["base"].items()), flush=True)
    allr = [r for r in acc if r["forecast_for"] <= a.last]
    print("ALL forecast years " + " ".join(str(r["forecast_for"]) for r in allr), flush=True)
    for m in MODELS:
        print(f"  {m:16s} " + "  ".join(f"{k} {np.mean([r[m][k] for r in allr]):.3f}" for k in ("up", "up25", "took", "down", "down20", "half", "spearman")), flush=True)
    print("  base             " + "  ".join(f"{k} {np.mean([r[k] for r in allr]):.3f}" for k in ("up_base", "up25_base", "took_base", "down_base", "down20_base", "half_base")), flush=True)
    cf = {n: round(float(np.mean([r["ctx_coef"][n] for r in pre])), 4) for n in CTX} if pre else {}
    print("context coefficients (history+context ridge, standardised, 2017-2019): " + "; ".join(f"{n} {v:+.3f}" for n, v in cf.items()), flush=True)
    out["summary_2017_2019"] = summ
    RS = [c for c in rises.values() if c["flag_year"] <= 2019 and c["share_multiple"].get("x1", 0) > 1]
    RS.sort(key=lambda c: -c["peak_multiple"] * math.log1p(sum(c["counts"].get(yy, 0) for yy in range(c["flag_year"] + 1, a.last + 1))))
    FS = [c for c in fades.values() if c["flag_year"] <= 2018 and c["count_at_flag"] >= 15
          and c["share_multiple"].get("x1", 9) < 0.8 and c["share_multiple"].get("x3", 9) < 0.6]
    FS.sort(key=lambda c: -c["count_at_flag"] * (1 - c["share_multiple"]["x3"]))
    out["rising"], out["fading"] = RS[:a.keep], FS[:a.keep]
    for tag, L in (("RISE", RS[:25]), ("FADE", FS[:15])):
        for c in L:
            print(f"  {tag} {c['concept'][:48]} | flag {c['flag_year']} rank {c['rank']}/{c['of']} n {c['count_at_flag']} {'rose' if c['rose_last'] else 'fell'} last yr | "
                  + " ".join(f"{yy}:{c['counts'][yy]}" for yy in sorted(c['counts']) if yy >= c['flag_year'] - 2), flush=True)
    out["ctx_coef"] = cf
    if a.dump_all:
        Path(a.dump_all).write_text(json.dumps({"field": a.field, "N": N, "concepts": allu}, default=str), encoding="utf-8")
    Path(a.out).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
