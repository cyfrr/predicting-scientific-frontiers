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


SHARD = 40_000_000  # triple occurrences sorted at a time


def triple_csr(arrs: Sequence[Sequence[int]], V: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sorted unique triple keys, starts and members (papers holding each triple, ascending), built in shards of the smallest concept
    (2026-12-23 memory fix). Keys are ordered by the smallest concept first, so the sorted shards laid end to end are the sorted whole:
    same result as sorting every occurrence at once, but only one shard's sorting arrays exist at a time."""
    es = [np.sort(np.asarray(h, dtype=np.int64)) for h in arrs]
    per_a = np.zeros(V + 1, dtype=np.int64)
    offs: dict[int, np.ndarray] = {}
    for e in es:
        n = len(e)
        if n < 3:
            continue
        if n not in offs:  # offs[n][i] = number of triples of n concepts whose first position is before i
            r = n - 1 - np.arange(n)
            offs[n] = np.concatenate([[0], np.cumsum(r * (r - 1) // 2)])
        np.add.at(per_a, e, np.diff(offs[n]))
    total = int(per_a.sum())
    if not total:
        return np.zeros(0, dtype=np.int64), np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int32)
    shard = np.cumsum(per_a) // SHARD
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(shard)) + 1, [V + 1]])
    members = np.empty(total, dtype=np.int32)
    uks, cnts, at = [], [], 0
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        keys, owner = [], []
        for i, e in enumerate(es):
            n = len(e)
            if n < 3:
                continue
            p, q = np.searchsorted(e, (lo, hi))
            s, t = offs[n][p], offs[n][q]
            if s == t:
                continue
            c = e[comb_index(n, 3)[s:t]]
            keys.append((c[:, 0] * V + c[:, 1]) * V + c[:, 2])
            owner.append(np.full(len(c), i, dtype=np.int32))
        if not keys:
            continue
        tk, to = np.concatenate(keys), np.concatenate(owner)
        del keys, owner
        perm = np.argsort(tk, kind="stable")
        tk = tk[perm]
        members[at:at + len(tk)] = to[perm]
        at += len(tk)
        first = np.flatnonzero(np.concatenate([[True], tk[1:] != tk[:-1]]))
        uks.append(tk[first])
        cnts.append(np.diff(np.append(first, len(tk))).astype(np.int32))
    uk = np.concatenate(uks)
    del uks
    starts = np.zeros(len(uk) + 1, dtype=np.uint32 if total < 2**32 - 1 else np.int64)
    np.cumsum(np.concatenate(cnts), out=starts[1:], dtype=starts.dtype)
    return uk, starts, members


def csr_rows(starts: np.ndarray, members: np.ndarray, rows) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For the triples rows (index array): the papers of all of them end to end, the row each belongs to, and where each row begins."""
    s = starts[rows].astype(np.int64)
    n = starts[np.asarray(rows) + 1].astype(np.int64) - s
    begin = np.cumsum(n) - n
    return members[np.repeat(s - begin, n) + np.arange(int(n.sum()))], np.repeat(np.arange(len(n)), n), begin


class TripleIndex:
    """Sorted unique triples of the history papers and, for each triple, the papers that contain it (CSR layout)."""

    def __init__(self, arrs: Sequence[Sequence[int]], V: int, table: dict | None = None):
        """table: a triplemodel.history_table of the SAME arrs; its triples are reused instead of enumerating them again (X74)."""
        self.V = int(V)
        self.arrs = [np.sort(np.asarray(a, dtype=np.int64)) for a in arrs]
        self.keys, self.starts, self.members = (table["keys"], table["starts"], table["members"]) if table is not None else triple_csr(self.arrs, V)

    def docs(self, u: int) -> np.ndarray:
        return self.members[int(self.starts[u]):int(self.starts[u + 1])]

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


class _Weight:
    """Total weight of the papers of a triple, on demand."""

    def __init__(self, index, weight):
        self.index, self.weight = index, weight

    def __getitem__(self, u):
        return np.bincount(np.zeros(len(self.index.docs(u)), dtype=int), weights=self.weight[self.index.docs(u)], minlength=1)[0]


def greedy_cover(index: TripleIndex, weight: np.ndarray, L: int, pack: bool = True, max_ext: int = 12, seed_cap: int = 2_000_000, gamma: float = 0.0, prior: np.ndarray | None = None, share: bool = False) -> tuple[list[tuple[int, ...]], list[float]]:
    """Lazy greedy maximum weighted coverage over triples; returns up to L candidates and the reward each one newly earned.

    A history paper stands for papers like it that may appear next year; each triple of it that is listed gives such a paper one more chance to be matched. The reward of a paper covered c times is weight * (1 - gamma^c) / (1 - gamma): the j-th cover adds
    weight * gamma^(j-1). gamma = 0 is the plain cover (a paper counts once, the list stops when every history paper is covered); gamma -> 1 counts every listed triple fully (ranking by count); in between, a paper is worth less each time it is covered again.
    prior (one value per triple of the index): multiplies the reward of a triple by its learned probability of occurring next year. share=True (needs a prior; diary D19) divides each triple's reward by the weight of the papers that contain it, so that the reward is prior x the still-UNCOVERED SHARE of those papers, not prior x the count: the history count is then not used twice (the learned probability already contains it).
    pack=False returns the chosen triples themselves (3 concepts), for testing against a naive greedy. pack=True adds to every chosen triple the 4th concept (taken from the papers that contain it, at most max_ext most frequent) with the largest extra reward.
    """
    V = index.V
    n_docs = len(weight)
    # 2026-12-23 memory fix: rewards are computed in blocks and only the seed_cap largest are kept (same triples, same order as a stable
    # sort of all of them); a triple's own weight tw is recomputed when asked for (share=True)
    idx_keep, g_keep = np.zeros(0, dtype=np.int64), np.zeros(0)
    BL = 5_000_000
    for s0 in range(0, len(index.keys), BL):
        rows = np.arange(s0, min(s0 + BL, len(index.keys)))
        m_, r_, _ = csr_rows(index.starts, index.members, rows)
        g_ = np.bincount(r_, weights=weight[m_], minlength=len(rows))
        if prior is not None:
            g_ = prior[rows].astype(float) if share else g_ * prior[rows]
        idx_keep, g_keep = np.concatenate([idx_keep, rows]), np.concatenate([g_keep, g_])
        if len(g_keep) > seed_cap:
            ok_ = g_keep >= np.partition(g_keep, len(g_keep) - seed_cap)[len(g_keep) - seed_cap]
            idx_keep, g_keep = idx_keep[ok_], g_keep[ok_]
    o_ = np.argsort(-g_keep, kind="stable")[:seed_cap]
    top, gtop = idx_keep[o_], g_keep[o_]
    tw = _Weight(index, weight) if share else None
    heap = [(-float(g), int(u)) for u, g in zip(top, gtop) if g > 0]
    del idx_keep, g_keep, top, gtop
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
