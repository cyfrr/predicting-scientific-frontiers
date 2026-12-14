"""Greedy weighted coverage at the level of triples, for long candidate lists (owner goal D14: recall above 0.7; diary R82).

Why. Under the 3-of-4 rule a paper is matched when one of its triples lies in a candidate (triples.py). The persistence lists of R66 to R69 chose candidates by greedy maximum coverage of the history papers, but from a pool capped at 60,000 candidates, which is too small for
lists of tens of thousands. Here the greedy rule runs over ALL history triples with lazy gain updates, and every chosen triple is packed into a 4-concept candidate by adding the 4th concept that covers the most further uncovered history paper weight.
The weight of a history paper (for example a recency weight) plays the role of the probability that a paper like it appears next year.
"""
from __future__ import annotations

import heapq
from itertools import combinations
from typing import Sequence

import numpy as np


_COMB: dict[tuple[int, int], np.ndarray] = {}


def comb_index(n: int, k: int) -> np.ndarray:
    """Positions of all k-subsets of range(n), in itertools.combinations order (cached per size)."""
    c = _COMB.get((n, k))
    if c is None:
        c = np.array(list(combinations(range(n), k)), dtype=np.int32).reshape(-1, k)
        _COMB[(n, k)] = c
    return c


def small_int(x: np.ndarray) -> np.ndarray:
    """int32 copy of a non-negative index array when it fits (X74 memory audit: halves the per-occurrence arrays)."""
    return x.astype(np.int32) if (len(x) == 0 or int(x.max()) < 2**31 - 1) else x


def all_triples(arrs: Sequence[Sequence[int]], V: int) -> tuple[np.ndarray, np.ndarray]:
    """Key of every triple of every paper (sorted concepts a < b < c, key (a V + b) V + c) and the paper it belongs to (int32).
    Same keys and order as the former loop over itertools.combinations, without the Python tuples (X74)."""
    keys, owner = [], []
    for i, h in enumerate(arrs):
        e = np.sort(np.asarray(h, dtype=np.int64))
        if len(e) < 3:
            continue
        c = e[comb_index(len(e), 3)]
        keys.append((c[:, 0] * V + c[:, 1]) * V + c[:, 2])
        owner.append(np.full(len(c), i, dtype=np.int32))
    if not keys:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int32)
    return np.concatenate(keys), np.concatenate(owner)


class TripleIndex:
    """Sorted unique triples of the history papers and, for each triple, the papers that contain it (CSR layout)."""

    def __init__(self, arrs: Sequence[Sequence[int]], V: int, table: dict | None = None):
        """table: a triplemodel.history_table of the SAME arrs; its keys, inv and owner are reused instead of enumerating
        every triple again (X74: the index used to hold a second copy of all per-occurrence arrays)."""
        self.V = int(V)
        self.arrs = [np.sort(np.asarray(a, dtype=np.int64)) for a in arrs]
        if table is not None:
            self.keys, inv, to = table["keys"], table["inv"], table["owner"]
        else:
            tk, to = all_triples(self.arrs, V)
            self.keys, inv = np.unique(tk, return_inverse=True)
            del tk
            inv = small_int(inv)
        order = np.argsort(inv, kind="stable")
        self.members = to[order]
        del order
        self.starts = np.concatenate([[0], np.cumsum(np.bincount(inv, minlength=len(self.keys)))])
        self.inv = inv
        self.owner = to

    def docs(self, u: int) -> np.ndarray:
        return self.members[self.starts[u]:self.starts[u + 1]]

    def decode(self, u: int) -> tuple[int, int, int]:
        k = int(self.keys[u])
        V = self.V
        return k // (V * V), (k // V) % V, k % V

    def lookup(self, keys: np.ndarray) -> np.ndarray:
        """Index of each key in the table, or -1 when the triple never occurred."""
        i = np.searchsorted(self.keys, keys)
        i[i >= len(self.keys)] = 0
        ok = self.keys[i] == keys
        return np.where(ok, i, -1)


def greedy_cover(index: TripleIndex, weight: np.ndarray, L: int, pack: bool = True, max_ext: int = 12, seed_cap: int = 2_000_000, gamma: float = 0.0, prior: np.ndarray | None = None, share: bool = False) -> tuple[list[tuple[int, ...]], list[float]]:
    """Lazy greedy maximum weighted coverage over triples; returns up to L candidates and the reward each one newly earned.

    A history paper stands for papers like it that may appear next year; each triple of it that is listed gives such a paper one more chance to be matched. The reward of a paper covered c times is weight * (1 - gamma^c) / (1 - gamma): the j-th cover adds
    weight * gamma^(j-1). gamma = 0 is the plain cover (a paper counts once, the list stops when every history paper is covered); gamma -> 1 counts every listed triple fully (ranking by count); in between, a paper is worth less each time it is covered again.
    prior (one value per triple of the index): multiplies the reward of a triple by its learned probability of occurring next year. share=True (needs a prior; diary D19) divides each triple's reward by the weight of the papers that contain it, so that the reward is prior x the still-UNCOVERED SHARE of those papers, not prior x the count: the history count is then not used twice (the learned probability already contains it).
    pack=False returns the chosen triples themselves (3 concepts), for testing against a naive greedy. pack=True adds to every chosen triple the 4th concept (taken from the papers that contain it, at most max_ext most frequent) with the largest extra reward.
    """
    V = index.V
    n_docs = len(weight)
    gain0 = np.bincount(index.inv, weights=weight[index.owner], minlength=len(index.keys))
    tw = gain0.copy()
    if prior is not None:
        gain0 = prior.astype(float).copy() if share else gain0 * prior
    top = np.argsort(-gain0, kind="stable")[:seed_cap]
    heap = [(-float(gain0[u]), int(u)) for u in top if gain0[u] > 0]
    heapq.heapify(heap)
    cnt = np.zeros(n_docs, dtype=np.int64)
    cands: list[tuple[int, ...]] = []
    gains: list[float] = []

    def mult(m):
        return (1.0 - gamma ** m) / (1.0 - gamma) if gamma < 1.0 else m.astype(float)

    while heap and len(cands) < L:
        g, u = heapq.heappop(heap)
        docs = index.docs(u)
        cur = float((weight[docs] * gamma ** cnt[docs]).sum()) * (1.0 if prior is None else float(prior[u]) / (float(tw[u]) if share else 1.0))
        if cur <= 1e-12:
            continue
        if heap and cur < -heap[0][0] - 1e-12:
            heapq.heappush(heap, (-cur, u))
            continue
        a, b, c = index.decode(u)
        cnt[docs] += 1
        if not pack:
            cands.append((a, b, c))
            gains.append(cur)
            continue
        occ: dict[int, int] = {}
        for d_ in docs[:60]:
            for x in index.arrs[d_]:
                x = int(x)
                if x not in (a, b, c):
                    occ[x] = occ.get(x, 0) + 1
        best_d, best_extra, best_docs, best_m = None, -1.0, None, None
        for d in sorted(occ, key=lambda x: (-occ[x], x))[:max_ext]:
            ks = np.array([(min(p, q, d) * V + sorted((p, q, d))[1]) * V + max(p, q, d) for p, q in ((a, b), (a, c), (b, c))], dtype=np.int64)
            idx = index.lookup(ks)
            idx = idx[idx >= 0]
            if len(idx) == 0:
                extra, du, mm = 0.0, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
            elif prior is None:
                du, mm = np.unique(np.concatenate([index.docs(i) for i in idx]), return_counts=True)
                extra = float((weight[du] * gamma ** cnt[du] * mult(mm)).sum())
            else:
                du = np.concatenate([index.docs(i) for i in idx])
                mm = np.ones(len(du), dtype=np.int64)
                extra = float(sum(prior[i] * (weight[index.docs(i)] * gamma ** cnt[index.docs(i)]).sum() / (tw[i] if share else 1.0) for i in idx))
            if extra > best_extra:
                best_d, best_extra, best_docs, best_m = d, extra, du, mm
        if best_d is None:
            continue
        np.add.at(cnt, best_docs, best_m)
        cands.append(tuple(sorted((a, b, c, best_d))))
        gains.append(cur + max(best_extra, 0.0))
    return cands, gains
