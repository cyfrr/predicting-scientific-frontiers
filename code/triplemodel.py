"""A learned model for TRIPLES (diary D14, plan: recall above 0.7).

Under the 3-of-4 rule a paper is matched when one of its triples (3 concepts) lies inside a listed candidate (see triples.py). The model therefore scores every triple that occurred in the history with the probability that it occurs in a paper of the
next year, from features of the triple itself; the ranking of triples is then packed into 4-concept candidates. Training uses earlier cutoffs only (labels: the triple occurs in a target paper of that cutoff year).
"""
from __future__ import annotations

from itertools import combinations
from typing import Sequence

import numpy as np

from .cover import all_triples, comb_index, csr_rows, triple_csr

EXTRA = False  # PREREG A64: larger-hyperedge features (k_mc.py --hyperedge-features); off for the frozen headline
EXTRA_FEATURES = ["log_size_mean", "log_size_min", "log_ext_sum", "share_small"]


BORROWED = False  # PREREG A65: borrowed evidence from related concepts (k_mc.py --borrowed); off for the frozen headline


def set_borrowed(on: bool = True) -> None:
    """A65: switch the borrowed-evidence features on (appends their names to FEATURES once)."""
    global BORROWED
    from .borrowed import BORROWED_FEATURES
    BORROWED = bool(on)
    if BORROWED and BORROWED_FEATURES[0] not in FEATURES:
        FEATURES.extend(BORROWED_FEATURES)


ANNOUNCE = False  # PREREG A66: leading-indicator features from announcements (k_mc.py --announcements); off for the frozen headline


def set_announce(on: bool = True) -> None:
    global ANNOUNCE
    from .announce import ANNOUNCE_FEATURES
    ANNOUNCE = bool(on)
    if ANNOUNCE and ANNOUNCE_FEATURES[0] not in FEATURES:
        FEATURES.extend(ANNOUNCE_FEATURES)


GROWTHFC = False  # T210 part A (owner D225): concept and area growth forecasts as features (k_mc.py --growth-features); off for the frozen headline


def set_growthfc(on: bool = True) -> None:
    global GROWTHFC
    from .growthfc import GROWTH_FEATURES
    GROWTHFC = bool(on)
    if GROWTHFC and GROWTH_FEATURES[0] not in FEATURES:
        FEATURES.extend(GROWTH_FEATURES)


def set_extra(on: bool = True) -> None:
    """A64: switch the larger-hyperedge features on (appends their names to FEATURES once)."""
    global EXTRA
    EXTRA = bool(on)
    if EXTRA and EXTRA_FEATURES[0] not in FEATURES:
        FEATURES.extend(EXTRA_FEATURES)


FEATURES = ["log_cnt_all", "log_cnt_b0", "log_cnt_b1", "log_cnt_b23", "w730", "last_age", "first_age", "pair_b0_min", "pair_b0_mean", "pair_all_min", "pair_all_mean", "pair_lift_min", "df_min", "df_mean", "growth_mean", "growth_max"]


def _all_triples(arrs: Sequence[Sequence[int]], V: int) -> tuple[np.ndarray, np.ndarray]:
    return all_triples(arrs, V)


def _all_pairs(arrs: Sequence[Sequence[int]], V: int) -> tuple[np.ndarray, np.ndarray]:
    keys, owner = [], []
    for i, h in enumerate(arrs):
        e = np.sort(np.asarray(h, dtype=np.int64))
        if len(e) < 2:
            continue
        c = e[comb_index(len(e), 2)]
        keys.append(c[:, 0] * V + c[:, 1])
        owner.append(np.full(len(c), i, dtype=np.int32))
    return np.concatenate(keys), np.concatenate(owner)


class LazyX:
    """The feature matrix, computed on demand for the rows asked (X132). 2026-12-23 memory fix: the per-triple counts and ages are no longer
    stored either; they are computed from the papers of the triple (starts, members). More than 9 in 10 triples occur in one paper, so storing
    them cost 40 bytes per triple for almost no information. X[rows] equals the former stored matrix exactly.
    Supports X[slice], X[index array] and len/shape; X[:] materialises it."""

    def __init__(self, uk, V, starts, members, blocks, ages, df_all, df0, df1, nh, upk, pc_all, pc0):
        self.__dict__.update(uk=uk, V=V, starts=starts, members=members, blocks=blocks, ages=ages, decay=np.exp(-ages / 730.0), df_all=df_all, df0=df0,
                             df1=df1, nh=nh, upk=upk, pc_all=pc_all, pc0=pc0)
        self.shape = (len(uk), 16)
        self.dtype = np.dtype(np.float32)

    def __len__(self):
        return self.shape[0]

    def __array__(self, dtype=None, copy=None):
        return self[:] if dtype is None else self[:].astype(dtype)

    def _pair(self, x, y):
        i = np.searchsorted(self.upk, x * self.V + y)
        return self.pc_all[i], self.pc0[i]

    def _rows(self, r):
        V, df_all, df0, df1 = self.V, self.df_all, self.df0, self.df1
        u = self.uk[r]
        X = np.empty((len(u), 16), dtype=np.float32)
        m, row, begin = csr_rows(self.starts, self.members, r)
        n = len(u)
        X[:, 0] = np.log1p(np.bincount(row, minlength=n).astype(float))
        b = self.blocks[m]
        for k, sel in enumerate((b == 0, b == 1, (b == 2) | (b == 3))):
            X[:, 1 + k] = np.log1p(np.bincount(row, weights=sel, minlength=n))
        X[:, 4] = np.bincount(row, weights=self.decay[m], minlength=n)
        age = self.ages[m]
        X[:, 5] = np.minimum(np.minimum.reduceat(age, begin).astype(np.float32), np.float32(1e5)) if n else 0
        X[:, 6] = np.maximum(np.maximum.reduceat(age, begin), 0.0) if n else 0
        c_ = u % V
        b_ = (u // V) % V
        a_ = u // (V * V)
        ab_all, ab0 = self._pair(a_, b_)
        ac_all, ac0 = self._pair(a_, c_)
        bc_all, bc0 = self._pair(b_, c_)
        p0 = np.log1p(np.stack([ab0, ac0, bc0]))
        pa = np.log1p(np.stack([ab_all, ac_all, bc_all]))
        lift = np.log((np.stack([ab_all, ac_all, bc_all]) + 0.5) * self.nh / (np.stack([df_all[a_] * df_all[b_], df_all[a_] * df_all[c_], df_all[b_] * df_all[c_]]) + 1.0))
        dfl = np.log1p(np.stack([df_all[a_], df_all[b_], df_all[c_]]))
        g = np.log((np.stack([df0[a_], df0[b_], df0[c_]]) + 1.0) / (np.stack([df1[a_], df1[b_], df1[c_]]) + 1.0))
        X[:, 7:] = np.column_stack([p0.min(axis=0), p0.mean(axis=0), pa.min(axis=0), pa.mean(axis=0), lift.min(axis=0), dfl.min(axis=0), dfl.mean(axis=0), g.mean(axis=0), g.max(axis=0)])
        return X

    def __getitem__(self, key):
        if isinstance(key, tuple):  # X[row, column]
            r = key[0]
            return self[[r]][0][key[1]] if np.ndim(r) == 0 and not isinstance(r, slice) else self[r][:, key[1]]
        if np.ndim(key) == 0 and not isinstance(key, slice):  # X[row]
            return self[[key]][0]
        n = self.shape[0]
        if isinstance(key, slice):
            idx = np.arange(n)[key]
        else:
            idx = np.asarray(key)
            if idx.dtype == bool:
                idx = np.flatnonzero(idx)
        CH = int(__import__("os").environ.get("TM_CHUNK", 250_000))
        out = np.empty((len(idx), 16), dtype=np.float32)
        for s0 in range(0, len(idx), CH):
            out[s0:s0 + CH] = self._rows(idx[s0:s0 + CH])
        return out


def _unique_inverse(tk):
    """np.unique(tk, return_inverse=True) with an int32 inverse and less temporary memory (X132): same keys and inverse."""
    perm = np.argsort(tk, kind="quicksort")
    srt = tk[perm]
    mask = np.empty(len(srt), dtype=bool)
    if len(srt):
        mask[0] = True
        np.not_equal(srt[1:], srt[:-1], out=mask[1:])
    uk = srt[mask]
    del srt
    imask = np.cumsum(mask, dtype=np.int64)
    imask -= 1
    del mask
    inv = np.empty(len(tk), dtype=np.int32 if len(uk) < 2**31 - 1 else np.int64)
    inv[perm] = imask
    return uk, inv


class LazyCol:
    """One value per triple, computed from its papers when asked (count, or recency-weighted count)."""

    def __init__(self, starts, members, w=None):
        self.starts, self.members, self.w = starts, members, w

    def __len__(self):
        return len(self.starts) - 1

    def __getitem__(self, key):
        rows = np.arange(len(self))[key] if isinstance(key, slice) else np.asarray(key)
        one = rows.ndim == 0
        m, row, _ = csr_rows(self.starts, self.members, np.atleast_1d(rows))
        out = np.bincount(row, weights=None if self.w is None else self.w[m], minlength=rows.size).astype(float)
        return out[0] if one else out

    def __array__(self, dtype=None, copy=None):
        a = np.concatenate([self[slice(s, s + 5_000_000)] for s in range(0, len(self), 5_000_000)] or [np.zeros(0)])
        return a if dtype is None else a.astype(dtype)

    def astype(self, dtype):
        return np.asarray(self).astype(dtype)

    def __neg__(self):
        return -np.asarray(self)


def history_table(arrs: Sequence[Sequence[int]], blocks: np.ndarray, ages: np.ndarray, V: int, rel: tuple | None = None, ann: tuple | None = None, gfc: tuple | None = None) -> dict:
    """Unique triples of the history papers (arrs, with block 0 = last year and age in days) and their feature matrix (LazyX, X132)."""
    uk, starts, members = triple_csr(arrs, V)
    n = len(uk)
    blocks = np.asarray(blocks)
    ages_f = np.asarray(ages, dtype=float)
    cnt_all = LazyCol(starts, members)
    w730 = LazyCol(starts, members, np.exp(-ages_f / 730.0))
    df_all = np.zeros(V)
    df0 = np.zeros(V)
    df1 = np.zeros(V)
    for h, b in zip(arrs, blocks):
        h = np.asarray(h, dtype=int)
        df_all[h] += 1
        if b == 0:
            df0[h] += 1
        elif b == 1:
            df1[h] += 1
    nh = float(len(arrs))
    pk, po = _all_pairs(arrs, V)
    upk, pinv = _unique_inverse(pk)
    pc_all = np.bincount(pinv, minlength=len(upk)).astype(float)
    pc0 = np.bincount(pinv, weights=(blocks == 0).astype(float)[po], minlength=len(upk))
    del pk, po, pinv
    X = LazyX(uk, V, starts, members, blocks, ages_f, df_all, df0, df1, nh, upk, pc_all, pc0)
    if EXTRA or BORROWED or ANNOUNCE or GROWTHFC:
        X = X[:]
        inv, to = np.repeat(np.arange(n), np.diff(starts.astype(np.int64))), members
        cnt_all = np.asarray(cnt_all)
    if EXTRA:
        size = np.array([len(h) for h in arrs], dtype=float)[to]
        size_mean = np.bincount(inv, weights=size, minlength=n) / np.maximum(cnt_all, 1.0)
        size_min = np.full(n, np.inf)
        np.minimum.at(size_min, inv, size)
        ext_sum = np.bincount(inv, weights=size - 3.0, minlength=n)
        small = np.bincount(inv, weights=(size <= 6).astype(float), minlength=n) / np.maximum(cnt_all, 1.0)
        X = np.column_stack([X, np.log(size_mean), np.log(size_min), np.log1p(ext_sum), small]).astype(np.float32)
    if BORROWED:
        from .borrowed import features as borrowed_features
        if rel is None:
            raise ValueError("A65: borrowed features need the relations (parents, neighbours, similarities) of this cutoff")
        X = np.column_stack([X, borrowed_features(uk, cnt_all, np.bincount(inv, weights=(blocks == 0).astype(float)[to], minlength=n), V, *rel)]).astype(np.float32)
    if ANNOUNCE:
        from .announce import features as announce_features
        if ann is None:
            raise ValueError("A66: announcement features need the announcement sets of this cutoff")
        X = np.column_stack([X, announce_features(uk, V, *ann)]).astype(np.float32)
    if GROWTHFC:
        from .growthfc import features as growth_features
        if gfc is None:
            raise ValueError("T210: growth features need the concept and area forecasts of this cutoff")
        X = np.column_stack([X, growth_features(uk, V, *gfc)]).astype(np.float32)
    return {"keys": uk, "X": X, "starts": starts, "members": members, "cnt_all": cnt_all, "w730": w730}


def label_triples(uk: np.ndarray, target_arrs: Sequence[Sequence[int]], V: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For the history triples uk: y = occurs in at least one target paper; also, for every target triple that is a history triple, its position in uk and the target paper it belongs to."""
    y = np.zeros(len(uk), dtype=bool)
    ps, os_ = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int32)]
    for s0 in range(0, len(target_arrs) if len(uk) else 0, 2000):  # 2,000 papers at a time (2026-12-23 memory fix)
        tk, to = _all_triples(target_arrs[s0:s0 + 2000], V)
        pos = np.searchsorted(uk, tk)
        pos[pos >= len(uk)] = 0
        seen = uk[pos] == tk
        y[pos[seen]] = True
        ps.append(pos[seen])
        os_.append(to[seen] + np.int32(s0))
    return y, np.concatenate(ps), np.concatenate(os_), np.arange(len(target_arrs))


def recall_by_rank(score: np.ndarray, pos: np.ndarray, owner: np.ndarray, n_targets: int, y: np.ndarray, Ts: Sequence[int], levels: Sequence[float] = (0.5, 0.6, 0.7, 0.8)) -> dict:
    """Rank the triples by descending score; for each T the share of target papers that contain one of the top T triples, the precision of the top T triples (share that occur in a target paper), and the T needed for each recall level."""
    order = np.argsort(-score, kind="stable")
    rank = np.empty(len(score), dtype=np.int64)
    rank[order] = np.arange(len(score))
    big = np.iinfo(np.int64).max
    best = np.full(n_targets, big, dtype=np.int64)
    np.minimum.at(best, owner, rank[pos])
    cum = np.cumsum(y[order])
    rows = []
    for T in Ts:
        if T > len(score):
            break
        rows.append((int(T), float((best < T).mean()), float(cum[T - 1] / T)))
    ceil = float((best < big).mean())
    srt = np.sort(best[best < big])
    need = {}
    for lv in levels:
        k = int(np.ceil(lv * n_targets)) - 1
        need[lv] = None if ceil < lv or k >= len(srt) else int(srt[k]) + 1
    return {"rows": rows, "ceiling": ceil, "need": need, "order": order}
