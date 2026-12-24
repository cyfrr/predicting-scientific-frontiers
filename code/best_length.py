"""Theoretical best length of a paper list (owner 2026-12-24): the length that maximises the balance of papers named and predictions that came true,
one to one:  F = 2 h / (N + L),  h = largest one-to-one matching of the first L predictions with the N papers of the year. HINDSIGHT: the year's papers are used.
Also the longest list with came true at least .9. Writes the list cut at the best length with every matching paper, for the web page.
    python3 scripts/best_length.py --list <list json> --dump <fpdump json (papers and their concepts)> --out <json>
"""
import argparse
import json

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import maximum_bipartite_matching


def matches(cands, papers):
    v = {}
    for c in cands:
        for k in c:
            v.setdefault(k, len(v))
    def inc(g):
        r = [i for i, c in enumerate(g) for k in set(c) if k in v]
        c_ = [v[k] for c in g for k in set(c) if k in v]
        return sparse.csr_matrix((np.ones(len(r), dtype=np.int16), (r, c_)), shape=(len(g), len(v)))
    A, B = inc(cands), inc(papers).T.tocsr()
    out = []
    for i in range(0, A.shape[0], 500):
        M = (A[i:i + 500] @ B).tocsr()
        M.data = (M.data >= 3).astype(np.int8)
        M.eliminate_zeros()
        out.append(M)
    return sparse.vstack(out).tocsr()


def hits(M, L):
    m = maximum_bipartite_matching(M[:L], perm_type="column")
    return int((m >= 0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    J = json.load(open(a.list, encoding="utf-8"))
    D = json.load(open(a.dump, encoding="utf-8"))
    keys = {int(j): tuple(k[:2]) for j, k in D["keys"].items()}
    papers = [[keys[j] for j in g] for g in D["tg4"]]
    cands = [[tuple(k[:2]) for k in c["concepts"]] for c in J["candidates"]]
    N, n = len(papers), len(cands)
    M = matches(cands, papers)
    F = lambda L, h: 2 * h / (N + L)
    H = {}
    def at(L):
        if L not in H:
            H[L] = hits(M, L)
        return H[L]
    for L in range(int(.1 * N), min(n, int(1.6 * N)) + 1, max(1, int(.05 * N))):
        at(L)
    at(n) if n <= 1.6 * N else None
    for step in (max(1, int(.01 * N)), max(1, int(.002 * N))):
        b = max(H, key=lambda L: F(L, H[L]))
        for L in range(max(1, b - 6 * step), min(n, b + 6 * step) + 1, step):
            at(L)
    best = max(H, key=lambda L: (F(L, H[L]), -L))
    p9 = max([L for L in H if H[L] / L >= .9], default=0)
    pub = min(J["length"], n)
    say = lambda t, L: print(f"   {t:24s} {L:6d} ({L / N:.2f} x N)  named {at(L) / N:.4f}  came true {at(L) / L:.4f}  balance {F(L, at(L)):.4f}  any match {np.diff(M[:L].indptr).astype(bool).mean():.4f}")
    print(f"== {a.list.split('/')[-1]}: {N} papers, list saved to {n}")
    say("published", pub)
    say("best balance", best)
    if p9:
        say("longest at .9", p9)
    if best >= n - .02 * N and n < 1.5 * N:
        print("   NOTE the best length is at the end of the saved list; it may lie beyond")
    m = maximum_bipartite_matching(M[:best], perm_type="column")
    pm = [str(x) for x in D["pm4"]]
    rows = [dict(c=[list(k) for k in cands[i]], p=J["candidates"][i].get("p"), one=(pm[m[i]] if m[i] >= 0 else None), all=[pm[j] for j in M[i].indices]) for i in range(best)]
    json.dump(dict(year=J["year"], N=N, published=pub, best=best, hits=at(best), named=at(best) / N, came_true=at(best) / best, balance=F(best, at(best)),
                   curve=[[L, H[L]] for L in sorted(H)], preds=rows), open(a.out, "w", encoding="utf-8"))


if __name__ == "__main__":
    main()
