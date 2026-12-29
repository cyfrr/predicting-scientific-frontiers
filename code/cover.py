from __future__ import annotations
import os
import heapq
from itertools import combinations
from typing import Sequence
import numpy as np
RECENT = os.environ.get('COVER_RECENT') == '1'
ALL_DOCS = os.environ.get('COVER_ALL') == '1'
UNIQUE = os.environ.get('COVER_UNIQUE') == '1'
FOURTH = os.environ.get('COVER_FOURTH', '')
_COMB: dict[tuple[int, int], np.ndarray] = {}

def comb_index(n: int, k: int) -> np.ndarray:
    c = _COMB.get((n, k))
    if c is None:
        c = np.array(list(combinations(range(n), k)), dtype=np.int32).reshape(-1, k)
        _COMB[n, k] = c
    return c

def small_int(x: np.ndarray) -> np.ndarray:
    return x.astype(np.int32) if len(x) == 0 or int(x.max()) < 2 ** 31 - 1 else x

def all_triples(arrs: Sequence[Sequence[int]], V: int) -> tuple[np.ndarray, np.ndarray]:
    keys, owner = ([], [])
    for i, h in enumerate(arrs):
        e = np.sort(np.asarray(h, dtype=np.int64))
        if len(e) < 3:
            continue
        c = e[comb_index(len(e), 3)]
        keys.append((c[:, 0] * V + c[:, 1]) * V + c[:, 2])
        owner.append(np.full(len(c), i, dtype=np.int32))
    if not keys:
        return (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int32))
    return (np.concatenate(keys), np.concatenate(owner))
SHARD = 40000000

def triple_csr(arrs: Sequence[Sequence[int]], V: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    es = [np.sort(np.asarray(h, dtype=np.int64)) for h in arrs]
    per_a = np.zeros(V + 1, dtype=np.int64)
    offs: dict[int, np.ndarray] = {}
    for e in es:
        n = len(e)
        if n < 3:
            continue
        if n not in offs:
            r = n - 1 - np.arange(n)
            offs[n] = np.concatenate([[0], np.cumsum(r * (r - 1) // 2)])
        np.add.at(per_a, e, np.diff(offs[n]))
    total = int(per_a.sum())
    if not total:
        return (np.zeros(0, dtype=np.int64), np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int32))
    shard = np.cumsum(per_a) // SHARD
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(shard)) + 1, [V + 1]])
    members = np.empty(total, dtype=np.int32)
    uks, cnts, at = ([], [], 0)
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        keys, owner = ([], [])
        for i, e in enumerate(es):
            n = len(e)
            if n < 3:
                continue
            p, q = np.searchsorted(e, (lo, hi))
            s, t = (offs[n][p], offs[n][q])
            if s == t:
                continue
            c = e[comb_index(n, 3)[s:t]]
            keys.append((c[:, 0] * V + c[:, 1]) * V + c[:, 2])
            owner.append(np.full(len(c), i, dtype=np.int32))
        if not keys:
            continue
        tk, to = (np.concatenate(keys), np.concatenate(owner))
        del keys, owner
        perm = np.argsort(tk, kind='stable')
        tk = tk[perm]
        members[at:at + len(tk)] = to[perm]
        at += len(tk)
        first = np.flatnonzero(np.concatenate([[True], tk[1:] != tk[:-1]]))
        uks.append(tk[first])
        cnts.append(np.diff(np.append(first, len(tk))).astype(np.int32))
    uk = np.concatenate(uks)
    del uks
    starts = np.zeros(len(uk) + 1, dtype=np.uint32 if total < 2 ** 32 - 1 else np.int64)
    np.cumsum(np.concatenate(cnts), out=starts[1:], dtype=starts.dtype)
    return (uk, starts, members)

def csr_rows(starts: np.ndarray, members: np.ndarray, rows) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = starts[rows].astype(np.int64)
    n = starts[np.asarray(rows) + 1].astype(np.int64) - s
    begin = np.cumsum(n) - n
    return (members[np.repeat(s - begin, n) + np.arange(int(n.sum()))], np.repeat(np.arange(len(n)), n), begin)

class TripleIndex:

    def __init__(self, arrs: Sequence[Sequence[int]], V: int, table: dict | None=None):
        self.V = int(V)
        self.arrs = [np.sort(np.asarray(a, dtype=np.int64)) for a in arrs]
        self.keys, self.starts, self.members = (table['keys'], table['starts'], table['members']) if table is not None else triple_csr(self.arrs, V)

    def docs(self, u: int) -> np.ndarray:
        return self.members[int(self.starts[u]):int(self.starts[u + 1])]

    def decode(self, u: int) -> tuple[int, int, int]:
        k = int(self.keys[u])
        V = self.V
        return (k // (V * V), k // V % V, k % V)

    def lookup(self, keys: np.ndarray) -> np.ndarray:
        i = np.searchsorted(self.keys, keys)
        i[i >= len(self.keys)] = 0
        ok = self.keys[i] == keys
        return np.where(ok, i, -1)

class _Weight:

    def __init__(self, index, weight):
        self.index, self.weight = (index, weight)

    def __getitem__(self, u):
        return np.bincount(np.zeros(len(self.index.docs(u)), dtype=int), weights=self.weight[self.index.docs(u)], minlength=1)[0]

def greedy_cover(index: TripleIndex, weight: np.ndarray, L: int, pack: bool=True, max_ext: int=12, seed_cap: int=2000000, gamma: float=0.0, prior: np.ndarray | None=None, share: bool=False) -> tuple[list[tuple[int, ...]], list[float]]:
    V = index.V
    n_docs = len(weight)
    idx_keep, g_keep = (np.zeros(0, dtype=np.int64), np.zeros(0))
    BL = 5000000
    for s0 in range(0, len(index.keys), BL):
        rows = np.arange(s0, min(s0 + BL, len(index.keys)))
        m_, r_, _ = csr_rows(index.starts, index.members, rows)
        g_ = np.bincount(r_, weights=weight[m_], minlength=len(rows))
        if prior is not None:
            g_ = prior[rows].astype(float) if share else g_ * prior[rows]
        idx_keep, g_keep = (np.concatenate([idx_keep, rows]), np.concatenate([g_keep, g_]))
        if len(g_keep) > seed_cap:
            ok_ = g_keep >= np.partition(g_keep, len(g_keep) - seed_cap)[len(g_keep) - seed_cap]
            idx_keep, g_keep = (idx_keep[ok_], g_keep[ok_])
    o_ = np.argsort(-g_keep, kind='stable')[:seed_cap]
    top, gtop = (idx_keep[o_], g_keep[o_])
    tw = _Weight(index, weight) if share else None
    heap = [(-float(g), int(u)) for u, g in zip(top, gtop) if g > 0]
    del idx_keep, g_keep, top, gtop
    heapq.heapify(heap)
    cnt = np.zeros(n_docs, dtype=np.int64)
    cands: list[tuple[int, ...]] = []
    gains: list[float] = []
    listed: set = set()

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
        for d_ in docs if ALL_DOCS else docs[-60:] if RECENT else docs[:60]:
            for x in index.arrs[d_]:
                x = int(x)
                if x not in (a, b, c):
                    occ[x] = occ.get(x, 0) + 1
        best_d, best_extra, best_docs, best_m = (None, -1.0, None, None)
        pool = sorted(occ, key=lambda x: (-occ[x], x))
        if UNIQUE:
            pool = [d for d in pool if tuple(sorted((a, b, c, d))) not in listed]
        if FOURTH and pool:
            pool = pool if FOURTH == 'random' else pool[:max_ext]
            pool = [pool[(a * 73856093 ^ b * 19349663 ^ c * 83492791 ^ len(cands) * 2654435761) % len(pool)]]
        for d in pool[:max_ext]:
            ks = np.array([(min(p, q, d) * V + sorted((p, q, d))[1]) * V + max(p, q, d) for p, q in ((a, b), (a, c), (b, c))], dtype=np.int64)
            idx = index.lookup(ks)
            idx = idx[idx >= 0]
            if len(idx) == 0:
                extra, du, mm = (0.0, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
            elif prior is None:
                du, mm = np.unique(np.concatenate([index.docs(i) for i in idx]), return_counts=True)
                extra = float((weight[du] * gamma ** cnt[du] * mult(mm)).sum())
            else:
                du = np.concatenate([index.docs(i) for i in idx])
                mm = np.ones(len(du), dtype=np.int64)
                extra = float(sum((prior[i] * (weight[index.docs(i)] * gamma ** cnt[index.docs(i)]).sum() / (tw[i] if share else 1.0) for i in idx)))
            if extra > best_extra:
                best_d, best_extra, best_docs, best_m = (d, extra, du, mm)
        if best_d is None:
            continue
        np.add.at(cnt, best_docs, best_m)
        cands.append(tuple(sorted((a, b, c, best_d))))
        if UNIQUE:
            listed.add(cands[-1])
        gains.append(cur + max(best_extra, 0.0))
    return (cands, gains)
