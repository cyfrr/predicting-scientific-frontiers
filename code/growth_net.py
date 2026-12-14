"""G2 (owner D219, 2026-12-09; plan docs/PLAN_G2_growth_network_2026-12-09.md): growth and fading of concepts and
research areas (hills) from their links, beside their own history (G1, growth_gaps.py).

Predictors at each cutoff t (all from data up to t):
  history   six yearly slices (velocity.features), as G1
  network   degree growth; bridging (share of a unit's papers that also touch another area, its change; participation
            of a concept's links over areas); random-walk momentum (expected recent growth reached in 1 to 3 steps of a
            walk on the cosine-weighted co-occurrence graph, or on the area graph); walk embedding (NetMF, the closed
            form of DeepWalk, window 5, 64 dimensions): mean recent growth of the 10 nearest concepts and closeness to
            the fastest-growing 5% of concepts
Models: ridge on history, on network, on both; gradient-boosted trees on both; and z(history) + z(network).
Measures with no single fixed bar (T195): Spearman; direction AUC; top 10% predicted landing in the field's real top
third and bottom 10% in the real bottom third (base 1/3); real change against the unit's own past swings (more than one
of its own year-to-year standard deviations); the G1 bars (+25% / -20%) for continuity.

  python scripts/growth_net.py --dataset-dir D --suffix X --field br --years 2017,2018,2019 --out gn_br.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).parent))
from velocity import LAGS, concept_counts, features, hill_counts, hills, load, target  # noqa: E402

T0 = time.time()


def log(msg):
    print(f"  [{time.time() - T0:6.0f} s] {msg}", flush=True)


def spear(a, b):
    from scipy.stats import spearmanr
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return round(float(spearmanr(a, b).correlation), 3)


def meas(pred, g, sd):
    from sklearn.metrics import roc_auc_score
    pred, g = np.asarray(pred, float), np.asarray(g, float)
    n = len(g)
    order = np.argsort(-pred, kind="stable")
    k = max(1, n // 10)
    top, bot = order[:k], order[-k:]
    hi, lo = np.quantile(g, 2 / 3), np.quantile(g, 1 / 3)
    z = g / sd
    mv = g != 0
    out = {"spearman": spear(pred, g),
           "auc": round(float(roc_auc_score(g[mv] > 0, pred[mv])), 3) if mv.any() and 0 < (g[mv] > 0).mean() < 1 else None,
           "top_third": round(float((g[top] >= hi).mean()), 3), "bottom_third": round(float((g[bot] <= lo).mean()), 3),
           "own_rise": round(float((z[top] > 1).mean()), 3), "own_rise_base": round(float((z > 1).mean()), 3),
           "own_fall": round(float((z[bot] < -1).mean()), 3), "own_fall_base": round(float((z < -1).mean()), 3),
           "rise25": round(float((g[top] > math.log(1.25)).mean()), 3), "rise25_base": round(float((g > math.log(1.25)).mean()), 3),
           "fall20": round(float((g[bot] < -math.log(1.25)).mean()), 3), "fall20_base": round(float((g < -math.log(1.25)).mean()), 3)}
    out["up"] = round(float((g[top] > 0).mean()), 3)
    out["up_base"] = round(float((g > 0).mean()), 3)
    out["down"] = round(float((g[bot] < 0).mean()), 3)
    out["down_base"] = round(float((g < 0).mean()), 3)
    out["top_third_recall"] = round(float((g[top] >= hi).sum() / max((g >= hi).sum(), 1)), 3)
    for q in (0.05, 0.2):
        kk = max(1, int(n * q))
        out[f"top_third_at{int(q * 100)}"] = round(float((g[order[:kk]] >= hi).mean()), 3)
        out[f"bottom_third_at{int(q * 100)}"] = round(float((g[order[-kk:]] <= lo).mean()), 3)
    return out


def own_sd(Xh):
    ls = Xh[:, :LAGS]
    d = ls[:, :-1] - ls[:, 1:]
    sd = np.sqrt((d ** 2).mean(1))  # swing around zero change: repeated earliest years count as no change
    return np.maximum(sd, 0.1)


def spectral_areas(by_year, t, min_c, k, seed=0):
    """Areas from the spectral shape of the concept hypergraph (D220): papers of t-2..t are hyperedges; clique expansion
    with hyperedge weight 1/(size-1) (the normalised hypergraph Laplacian of Zhou et al. 2006); the k leading
    eigenvectors of D^-1/2 W D^-1/2, rows normalised, grouped by k-means (Ng, Jordan and Weiss 2002)."""
    from scipy.sparse.linalg import eigsh
    from sklearn.cluster import KMeans
    ps = [ents for y in (t - 2, t - 1, t) for ents in by_year.get(y, [])]
    from collections import Counter
    df = Counter(e for ents in ps for e in ents)
    keep = {e for e, c in df.items() if c >= min_c and c <= 0.08 * max(len(ps), 1)}
    vocab = sorted(keep)
    idx = {e: i for i, e in enumerate(vocab)}
    rows, cols, ws = [], [], []
    for i, ents in enumerate(ps):
        js = [idx[e] for e in ents if e in idx]
        if len(js) < 2:
            continue
        for j in js:
            rows.append(i)
            cols.append(j)
            ws.append(1.0 / math.sqrt(len(js) - 1))
    A = sparse.csr_matrix((ws, (rows, cols)), shape=(len(ps), len(vocab)))
    W = (A.T @ A).tocsr()
    W.setdiag(0)
    W.eliminate_zeros()
    d = np.asarray(W.sum(1)).ravel()
    ok = np.where(d > 0)[0]
    W = W[ok][:, ok]
    d = d[ok]
    Dm = sparse.diags(1.0 / np.sqrt(d))
    k = min(k, len(ok) - 2)
    vals, vecs = eigsh(Dm @ W @ Dm, k=k, which="LA")
    X = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    lab = KMeans(n_clusters=k, n_init=4, random_state=seed).fit_predict(X)
    sizes = np.bincount(lab, minlength=k)
    order = {c: r for r, c in enumerate(np.argsort(-sizes))}
    return {vocab[ok[i]]: order[l] for i, l in enumerate(lab) if sizes[l] >= 3}


def area_counts(by_year, member, years):
    """Papers per area per year; a paper belongs to the area holding most of its concepts."""
    from collections import Counter
    out = {}
    for y in years:
        c = Counter()
        for ents in by_year.get(y, []):
            h = Counter(member[e] for e in ents if e in member)
            if h:
                c[h.most_common(1)[0][0]] += 1
        out[y] = c
    return out


def area_cut(net, t, member, nh):
    """Hypergraph weights between areas in year t: cut[A, B] (hyperedge weight 1/(size-1) per concept pair), volumes,
    normalised cut NC[A, B] = cut / min(vol A, vol B), conductance cut(A, rest) / vol A (merging = NC rising)."""
    A = net.inc(t)
    sz = np.asarray(A.sum(1)).ravel()
    w = np.where(sz > 1, 1.0 / np.maximum(sz - 1, 1), 0.0)
    hr = [(net.idx[e], h) for e, h in member.items() if e in net.idx]
    H = sparse.csr_matrix((np.ones(len(hr)), ([r for r, _ in hr], [h for _, h in hr])), shape=(net.n, nh))
    PH = (A @ H).toarray()  # concepts of each paper per area
    cut = PH.T @ (PH * w[:, None])
    vol = cut.sum(1)
    inner = np.diag(cut).copy()
    np.fill_diagonal(cut, 0.0)
    # inner weight counted from concept pairs: sum over papers of n_A (n_A - 1) w; the diagonal above holds n_A^2 w
    inner = inner - (PH * w[:, None]).sum(0)
    vol = cut.sum(1) + inner
    nc = cut / np.maximum(np.minimum(vol[:, None], vol[None, :]), 1e-9)
    cond = cut.sum(1) / np.maximum(vol, 1e-9)
    return nc, cond, vol


class Net:
    """Concept vocabulary, incidence matrices and graph features per year (cached)."""

    def __init__(self, by_year, cc, N, years_needed, min_vocab=5):
        self.by_year, self.cc, self.N = by_year, cc, N
        vocab = set()
        for y in years_needed:
            vocab |= {e for e, c in cc.get(y, {}).items() if c >= min_vocab}
        self.vocab = sorted(vocab)
        self.idx = {e: i for i, e in enumerate(self.vocab)}
        self.n = len(self.vocab)
        self._inc, self._g, self._emb = {}, {}, {}
        log(f"vocabulary {self.n} concepts")

    def df(self, t):
        a = np.zeros(self.n)
        for e, c in self.cc.get(t, {}).items():
            j = self.idx.get(e)
            if j is not None:
                a[j] = c
        return a

    def ls(self, t):
        return np.log((self.df(t) + 0.5) / self.N[t])

    def vel(self, t):
        """Recent growth of every concept, shrunk for small counts: last step and 3-year mean."""
        df = self.df(t)
        w = df / (df + 10.0)
        v1 = self.ls(t) - self.ls(t - 1) if (t - 1) in self.N else np.zeros(self.n)
        v3 = (self.ls(t) - self.ls(t - 3)) / 3.0 if (t - 3) in self.N else v1
        return v1 * w, v3 * w

    def inc(self, t):
        if t not in self._inc:
            rows, cols = [], []
            for i, ents in enumerate(self.by_year.get(t, [])):
                for e in ents:
                    j = self.idx.get(e)
                    if j is not None:
                        rows.append(i)
                        cols.append(j)
            self._inc[t] = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(self.by_year.get(t, [])), self.n))
        return self._inc[t]

    def graph(self, t):
        if t not in self._g:
            A = self.inc(t)
            W = (A.T @ A).tocsr()
            W.setdiag(0)
            W.data[W.data < 2] = 0
            W.eliminate_zeros()
            df = self.df(t)
            d = 1.0 / np.sqrt(np.maximum(df, 1.0))
            C = sparse.diags(d) @ W @ sparse.diags(d)
            rs = np.asarray(C.sum(1)).ravel()
            P = (sparse.diags(np.where(rs > 0, 1.0 / np.maximum(rs, 1e-12), 0.0)) @ C).tocsr()
            deg = np.diff(W.indptr).astype(float)
            wdeg = np.asarray(W.sum(1)).ravel()
            v1, v3 = self.vel(t)
            m1 = P @ v1
            m2 = P @ m1
            m3 = P @ m2
            mv3 = P @ v3
            self._g[t] = {"W": W, "deg": deg, "wdeg": wdeg, "m1": m1, "m2": m2, "m3": m3, "mv3": mv3, "v1": v1}
            log(f"graph {t}: {W.nnz // 2} links")
        return self._g[t]

    def emb(self, t, cap=4000, dim=64, T=5, min_df=20):
        """NetMF embedding of the concepts with min_df+ papers in year t (largest cap): nearest-neighbour momentum and
        closeness to the fastest-growing 5%."""
        if t not in self._emb:
            from sklearn.utils.extmath import randomized_svd
            df = self.df(t)
            V = np.argsort(-df)[:cap]
            V = V[df[V] >= min_df]
            W = self.graph(t)["W"]
            Wv = W[V][:, V].toarray().astype(np.float64)
            dg = Wv.sum(1)
            ok = dg > 0
            V, Wv, dg = V[ok], Wv[ok][:, ok], dg[ok]
            nn_mom, front = np.zeros(self.n), np.zeros(self.n)
            if len(V) > dim + 5:
                vol = Wv.sum()
                Pv = Wv / dg[:, None]
                S, Pr = np.zeros_like(Pv), np.eye(len(V))
                for _ in range(T):
                    Pr = Pr @ Pv
                    S += Pr
                M = np.log(np.maximum(vol / T * S / dg[None, :], 1.0))
                U, s, _ = randomized_svd(M, dim, random_state=0)
                E = U * np.sqrt(s)
                E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
                sim = E @ E.T
                np.fill_diagonal(sim, -np.inf)
                v1 = self.vel(t)[0][V]
                nb = np.argpartition(-sim, 10, axis=1)[:, :10]
                nn_mom[V] = v1[nb].mean(1)
                fr = np.argsort(-v1)[:max(1, len(V) // 20)]
                np.fill_diagonal(sim, 1.0)
                front[V] = sim[:, fr].mean(1)
            self._emb[t] = (nn_mom, front)
            log(f"embedding {t}: {len(V)} concepts")
        return self._emb[t]

    def bridge(self, t, member, nh):
        """Concept bridging and the area graph for one grouping (member: concept -> area)."""
        A = self.inc(t)
        hr = [(self.idx[e], h) for e, h in member.items() if e in self.idx]
        H = sparse.csr_matrix((np.ones(len(hr)), ([r for r, _ in hr], [h for _, h in hr])), shape=(self.n, nh))
        PH = (A @ H)
        PHb = (PH > 0).astype(np.float64).tocsr()
        nhp = np.asarray(PHb.sum(1)).ravel()
        multi = (nhp >= 2).astype(np.float64)
        df = self.df(t)
        bshare = (A.T @ multi) / np.maximum(df, 1.0)
        WH = (self.graph(t)["W"] @ H).toarray()
        s = WH.sum(1)
        part = 1.0 - ((WH / np.maximum(s, 1e-9)[:, None]) ** 2).sum(1)
        part[s == 0] = 0.0
        HW = (PHb.T @ PHb).toarray()
        touch = np.diag(HW).copy()
        off = HW - np.diag(touch)
        hb = (PHb.T @ multi) / np.maximum(touch, 1.0)
        return {"bshare": bshare, "part": part, "touch": touch, "off": off, "hbshare": hb}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--suffix", required=True)
    ap.add_argument("--field", required=True)
    ap.add_argument("--years", default="2017,2018,2019")
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--resolution", type=float, default=8.0)
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--areas", choices=("louvain", "spectral"), default="louvain")
    ap.add_argument("--show", type=int, default=12)
    ap.add_argument("--pool-cutoffs", type=int, default=1, help="choose the stacking weight on the mean of the last N training cutoffs")
    ap.add_argument("--mesh", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    years = [int(y) for y in a.years.split(",")]
    by_year = load(a.dataset_dir, a.suffix, max(years))
    by_year = {y: v for y, v in by_year.items() if y >= min(years) - 15}
    N = {y: len(p) for y, p in by_year.items()}
    print(f"{a.field}: papers per year " + ", ".join(f"{y}:{N[y]}" for y in sorted(N)), flush=True)
    ent = {}
    e = Path(a.dataset_dir) / f"entities{a.suffix}.json"
    if e.exists():
        ent = json.loads(e.read_text(encoding="utf-8"))
    from show_list import mesh_names, name
    mesh = mesh_names(a.mesh) if a.mesh else {}
    SPAM = re.compile(r"customer service|phone number|helpline|toll.?free|dogecoin", re.I)

    def cname(k):
        lab = ent.get(f"{k[0]}|{k[1]}")
        return lab if isinstance(lab, str) and lab else re.sub(r"\s*\[[^\]]*\]$", "", name(list(k), mesh))

    cc = concept_counts(by_year)
    need = [y for y in N if min(years) - 10 <= y <= max(years)]
    net = Net(by_year, cc, N, need)
    out = {"field": a.field, "N": N, "years": {}}
    ridge = lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0))  # noqa: E731

    ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
    WTS = (0.0, 0.25, 0.5, 1.0, 2.0)
    zs = lambda x: (x - x.mean()) / (x.std() or 1.0)  # noqa: E731
    area_cache = {}

    def areas(t):
        """Grouping made from data up to t only (no look-ahead for training cutoffs, D220)."""
        if t not in area_cache:
            if a.areas == "spectral":
                k = len(set(hills(by_year, t, 15, resolution=a.resolution).values()))
                member = spectral_areas(by_year, t, 15, k)
            else:
                member = hills(by_year, t, 15, resolution=a.resolution)
            nh = max(member.values()) + 1 if member else 0
            groups = {}
            for x, h in member.items():
                groups.setdefault(h, []).append(x)
            hc = area_counts(by_year, member, [y for y in range(t - LAGS, t + 2) if y in N])
            area_cache[t] = (member, nh, groups, hc, {})
            log(f"{a.areas} areas at {t}: {len(groups)}")
        return area_cache[t]

    def B(t_data, t_group):
        member, nh, _, _, bc = areas(t_group)
        if t_data not in bc:
            bc[t_data] = net.bridge(t_data, member, nh)
            bc[t_data]["nc"], bc[t_data]["cond"], bc[t_data]["vol"] = area_cut(net, t_data, member, nh)
        return bc[t_data]

    def concept_rows(t):
        units = [u for u, v in cc.get(t, {}).items() if v >= a.min_count]
        if not units:
            return None
        Xh = features(cc, N, units, t)
        j = np.array([net.idx[u] for u in units])
        tm = t - 1 if (t - 1) in N else t
        g0, g1 = net.graph(t), net.graph(tm)
        b0, b1 = B(t, t), B(tm, t)
        cols = [np.log1p(g0["deg"][j]) - np.log1p(g1["deg"][j]), np.log1p(g0["wdeg"][j]) - np.log1p(g1["wdeg"][j]),
                b0["bshare"][j], b0["bshare"][j] - b1["bshare"][j], b0["part"][j], b0["part"][j] - b1["part"][j],
                g0["m1"][j], g0["m2"][j], g0["m3"][j], g0["mv3"][j]]
        if not a.no_embed:
            nn_mom, front = net.emb(t)
            cols += [nn_mom[j], front[j]]
        return units, Xh, np.nan_to_num(np.column_stack(cols))

    def hill_rows(t):
        member, nh, groups, hc, _ = areas(t)
        units = [h for h, v in hc.get(t, {}).items() if v >= 10]
        if len(units) < 5:
            return None
        Xh = features(hc, N, units, t)
        tm = t - 1 if (t - 1) in N else t
        b0, b1 = B(t, t), B(tm, t)
        hv = np.array([math.log((hc.get(t, {}).get(h, 0) + 0.5) / N[t]) - math.log((hc.get(tm, {}).get(h, 0) + 0.5) / N[tm]) for h in range(nh)])
        off, touch = b0["off"], b0["touch"]
        Cm = off / np.sqrt(np.maximum(np.outer(touch, touch), 1.0))
        Ph = Cm / np.maximum(Cm.sum(1), 1e-12)[:, None]
        hm1 = Ph @ hv
        hm2 = Ph @ hm1
        dnc = b0["nc"] - b1["nc"]  # merging: normalised cut to each other area rising
        g0 = net.graph(t)
        df = net.df(t)
        emb = None if a.no_embed else net.emb(t)
        rows = []
        for h in units:
            mem = np.array([net.idx[x] for x in groups.get(h, []) if x in net.idx])
            w = df[mem] + 0.5 if len(mem) else np.ones(1)
            wm = (lambda v: float((v[mem] * w).sum() / w.sum()) if len(mem) else 0.0)  # noqa: E731
            r = [b0["hbshare"][h], b0["hbshare"][h] - b1["hbshare"][h], float((off[h] >= 3).sum()),
                 float((off[h] >= 3).sum() - (b1["off"][h] >= 3).sum()),
                 math.log1p(off[h].sum()) - math.log1p(b1["off"][h].sum()), hm1[h], hm2[h],
                 b0["cond"][h], b0["cond"][h] - b1["cond"][h], float(dnc[h].max()), float(np.clip(dnc[h], 0, None).sum()),
                 float((b0["nc"][h] * hv).sum() / max(b0["nc"][h].sum(), 1e-9)),
                 wm(g0["m1"]), wm(b0["bshare"] - b1["bshare"]), wm(b0["part"])]
            if emb is not None:
                r += [wm(emb[0]), wm(emb[1])]
            rows.append(r)
        return units, Xh, np.nan_to_num(np.array(rows, float))

    def tuned_ridge(tr, cols):
        """Ridge with alpha chosen on the last training cutoff (fit on the earlier ones), then refit on all."""
        X = lambda rows: np.hstack([r[0][c] for c in cols]) if len(cols) > 1 else rows[0][cols[0]]  # noqa: E731
        Xs = [np.hstack([x[0][c] for c in cols]) for x in tr]
        ys = [x[1] for x in tr]
        best = 1.0
        if len(tr) >= 2:
            sc = {}
            for al in ALPHAS:
                m = make_pipeline(StandardScaler(), Ridge(alpha=al)).fit(np.vstack(Xs[:-1]), np.concatenate(ys[:-1]))
                sc[al] = spear(m.predict(Xs[-1]), ys[-1]) or -9
            best = max(ALPHAS, key=lambda al: sc[al])
        return make_pipeline(StandardScaler(), Ridge(alpha=best)).fit(np.vstack(Xs), np.concatenate(ys)), best

    for Y in years:
        res = {}
        for kind, fn in (("concept", concept_rows), ("hill", hill_rows)):
            tr = []
            for tp in range(Y - 8, Y - 1):
                if tp - 3 < min(N) or tp + 1 > Y - 1:
                    continue
                r = fn(tp)
                if r:
                    counts = cc if kind == "concept" else areas(tp)[3]
                    tr.append(((r[0], r[1], r[2]), target(counts, N, r[0], tp)))
            r = fn(Y - 1)
            if not tr or not r or len(r[0]) < 5:
                continue
            units, Xh, Xn = r
            counts = cc if kind == "concept" else areas(Y - 1)[3]
            g = target(counts, N, units, Y - 1)
            sd = own_sd(Xh)
            Xh_tr = np.vstack([x[0][1] for x in tr])
            Xn_tr = np.vstack([x[0][2] for x in tr])
            y_tr = np.concatenate([x[1] for x in tr])
            P, alpha = {}, {}
            mh, alpha["history"] = tuned_ridge(tr, [1])
            mn, alpha["network"] = tuned_ridge(tr, [2])
            mb, alpha["both"] = tuned_ridge(tr, [1, 2])
            P["history"], P["network"], P["both"] = mh.predict(Xh), mn.predict(Xn), mb.predict(np.hstack([Xh, Xn]))
            P["both_trees"] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, random_state=0).fit(np.hstack([Xh_tr, Xn_tr]), y_tr).predict(np.hstack([Xh, Xn]))
            # stacked: weight on the network prediction chosen on the last training cutoff (can be 0)
            # T207 second try: the weight is chosen on the mean over the last --pool-cutoffs training cutoffs (1 = R542)
            wbest = 0.0
            evals = []
            for k in range(1, min(a.pool_cutoffs, len(tr) - 1) + 1):
                sub = tr[:len(tr) - k + 1]
                mh_, _ = tuned_ridge(sub[:-1], [1])
                mn_, _ = tuned_ridge(sub[:-1], [2])
                evals.append((zs(mh_.predict(sub[-1][0][1])), zs(mn_.predict(sub[-1][0][2])), sub[-1][1]))
            if evals:
                wbest = max(WTS, key=lambda w: float(np.mean([spear(ph + w * pn, yv) or -9 for ph, pn, yv in evals])))
            P["stack"] = zs(P["history"]) + wbest * zs(P["network"])
            names = (lambda u: cname(u)) if kind == "concept" else (lambda h, gr=areas(Y - 1)[2]: " / ".join(cname(x) for x in sorted(gr.get(h, []), key=lambda x: -cc.get(Y - 1, {}).get(x, 0))[:3]))
            keep = [i for i, u in enumerate(units) if not SPAM.search(names(u))]
            g, sd = g[keep], sd[keep]
            P = {k: v[keep] for k, v in P.items()}
            units = [units[i] for i in keep]
            k10 = max(1, len(units) // 10)
            th, tn = set(np.argsort(-P["history"])[:k10]), set(np.argsort(-P["network"])[:k10])
            fh, fn_ = set(np.argsort(P["history"])[:k10]), set(np.argsort(P["network"])[:k10])
            R = {"units": len(units), "train_rows": int(len(y_tr)), "alpha": alpha, "stack_weight": wbest,
                 "overlap": {"spearman_history_network": spear(P["history"], P["network"]),
                             "risers_shared": round(len(th & tn) / k10, 3), "fallers_shared": round(len(fh & fn_) / k10, 3)},
                 "models": {m: meas(p, g, sd) for m, p in P.items()}}
            cnt = np.array([counts.get(Y - 1, {}).get(u, 0) for u in units])
            o = np.argsort(-P["stack"])
            row = lambda i: [names(units[i]), int(cnt[i]), round(float(math.exp(g[i]) - 1), 3), round(float(g[i] / sd[i]), 2)]  # noqa: E731
            R["risers"] = [row(i) for i in o[:a.show]]
            R["fallers"] = [row(i) for i in o[::-1][:a.show]]
            res[kind] = R
            for m, x in R["models"].items():
                print(f"  {Y} {kind:7s} {m:10s} n {len(units):5d} sp {x['spearman']} auc {x['auc']} | top3 {x['top_third']} bot3 {x['bottom_third']} | up {x['up']} ({x['up_base']}) down {x['down']} ({x['down_base']})", flush=True)
            print(f"  {Y} {kind:7s} alpha {alpha} stack w {wbest} overlap {R['overlap']}", flush=True)
        out["years"][str(Y)] = res
        Path(a.out).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
