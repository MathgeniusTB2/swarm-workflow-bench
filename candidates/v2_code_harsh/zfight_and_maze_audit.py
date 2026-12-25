#!/usr/bin/env python3
"""Standalone pure-Python glTF 2.0 (.glb) & Luau block pack Z-fighting auditor.

Stdlib only, zero third-party packages, zero subprocess/os.system/os.popen calls.
Works cleanly under PATH="/nonexistent".
"""
from __future__ import annotations

import argparse
import decimal
import json
import math
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
GLB_MAGIC = 0x46546C67
GLB_CHUNK_JSON = 0x4E4F534A
GLB_CHUNK_BIN = 0x004E4942

COS_2DEG = math.cos(math.radians(2.0))
AREA_THRESH = 1e-4
DEGEN_AREA_THRESH = 1e-9
DEFAULT_EPS = 1e-3

MIN_HASH_LEVEL = 0
MAX_HASH_LEVEL = 6
MAX_REGULAR_SPAN = float(1 << MAX_HASH_LEVEL)  # 64.0
HUGE_SCALE_THRESH = 1e75
MAX_DAG_VISITS = 500_000
BVH_LEAF_MAX = 16
BVH_PAIR_THRESH = 256

COMP_FMT = {
    5120: ("b", 1),
    5121: ("B", 1),
    5122: ("h", 2),
    5123: ("H", 2),
    5125: ("I", 4),
    5126: ("f", 4),
}
TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

# ---------------------------------------------------------------------------
# 2D Polygon Clipping & Area (float64 & Decimal)
# ---------------------------------------------------------------------------

def _poly_area_2d(poly: list[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    x0, y0 = poly[0]
    for i in range(1, n - 1):
        x1, y1 = poly[i]
        x2, y2 = poly[i + 1]
        s += (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    return abs(s) * 0.5


def _clip_poly_to_halfplane_2d(
    poly: list[tuple[float, float]],
    nx: float,
    ny: float,
    c: float,
) -> list[tuple[float, float]]:
    """Keep points where nx*x + ny*y + c >= 0."""
    n = len(poly)
    if n == 0:
        return []
    out: list[tuple[float, float]] = []
    px, py = poly[n - 1]
    pd = nx * px + ny * py + c
    pin = pd >= 0.0
    for i in range(n):
        cx, cy = poly[i]
        cd = nx * cx + ny * cy + c
        cin = cd >= 0.0
        if cin:
            if not pin:
                denom = pd - cd
                if denom != 0.0:
                    t = pd / denom
                    out.append((px + t * (cx - px), py + t * (cy - py)))
            out.append((cx, cy))
        elif pin:
            denom = pd - cd
            if denom != 0.0:
                t = pd / denom
                out.append((px + t * (cx - px), py + t * (cy - py)))
        px, py, pd, pin = cx, cy, cd, cin
    return out


def _clip_tri_2d(
    subj: list[tuple[float, float]],
    clip: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman clip of convex 2D polygon subj by convex triangle clip."""
    # Ensure CCW orientation of clip triangle
    x0, y0 = clip[0]
    x1, y1 = clip[1]
    x2, y2 = clip[2]
    if (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0) < 0.0:
        clip = [clip[0], clip[2], clip[1]]
    poly = subj
    for i in range(3):
        ax, ay = clip[i]
        bx, by = clip[(i + 1) % 3]
        # Inside is left of edge a->b: -(by-ay)*(x-ax) + (bx-ax)*(y-ay) >= 0
        nx = -(by - ay)
        ny = bx - ax
        c = -(nx * ax + ny * ay)
        poly = _clip_poly_to_halfplane_2d(poly, nx, ny, c)
        if len(poly) < 3:
            return []
    return poly


def _decimal_cross(
    a: tuple[decimal.Decimal, decimal.Decimal, decimal.Decimal],
    b: tuple[decimal.Decimal, decimal.Decimal, decimal.Decimal],
) -> tuple[decimal.Decimal, decimal.Decimal, decimal.Decimal]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _decimal_dot(
    a: tuple[decimal.Decimal, decimal.Decimal, decimal.Decimal],
    b: tuple[decimal.Decimal, decimal.Decimal, decimal.Decimal],
) -> decimal.Decimal:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _decimal_clip_halfplane_2d(
    poly: list[tuple[decimal.Decimal, decimal.Decimal]],
    nx: decimal.Decimal,
    ny: decimal.Decimal,
    c: decimal.Decimal,
) -> list[tuple[decimal.Decimal, decimal.Decimal]]:
    zero = decimal.Decimal(0)
    n = len(poly)
    if n == 0:
        return []
    out: list[tuple[decimal.Decimal, decimal.Decimal]] = []
    px, py = poly[n - 1]
    pd = nx * px + ny * py + c
    pin = pd >= zero
    for i in range(n):
        cx, cy = poly[i]
        cd = nx * cx + ny * cy + c
        cin = cd >= zero
        if cin:
            if not pin:
                denom = pd - cd
                if denom != zero:
                    t = pd / denom
                    out.append((px + t * (cx - px), py + t * (cy - py)))
            out.append((cx, cy))
        elif pin:
            denom = pd - cd
            if denom != zero:
                t = pd / denom
                out.append((px + t * (cx - px), py + t * (cy - py)))
        px, py, pd, pin = cx, cy, cd, cin
    return out


def _decimal_poly_area_2d(
    poly: list[tuple[decimal.Decimal, decimal.Decimal]],
) -> decimal.Decimal:
    n = len(poly)
    if n < 3:
        return decimal.Decimal(0)
    s = decimal.Decimal(0)
    x0, y0 = poly[0]
    for i in range(1, n - 1):
        x1, y1 = poly[i]
        x2, y2 = poly[i + 1]
        s += (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    return abs(s) / decimal.Decimal(2)


def _narrowphase_decimal(
    tri1: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
    tri2: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
    eps: float,
) -> bool:
    """Exact Decimal (prec=80) narrowphase for huge-scale triangles (> 1e75)."""
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        D = decimal.Decimal.from_float
        zero = decimal.Decimal(0)

        p1 = tuple((D(v[0]), D(v[1]), D(v[2])) for v in tri1)
        p2 = tuple((D(v[0]), D(v[1]), D(v[2])) for v in tri2)

        # Put smaller-span triangle as A so shift origin is on the small triangle
        s1 = max(abs(p1[1][k] - p1[0][k]) for k in range(3)) + max(abs(p1[2][k] - p1[0][k]) for k in range(3))
        s2 = max(abs(p2[1][k] - p2[0][k]) for k in range(3)) + max(abs(p2[2][k] - p2[0][k]) for k in range(3))
        if s1 > s2:
            p1, p2 = p2, p1

        e1a = (p1[1][0] - p1[0][0], p1[1][1] - p1[0][1], p1[1][2] - p1[0][2])
        e1b = (p1[2][0] - p1[0][0], p1[2][1] - p1[0][1], p1[2][2] - p1[0][2])
        n1r = _decimal_cross(e1a, e1b)
        len1_sq = _decimal_dot(n1r, n1r)
        if len1_sq == zero:
            return False
        len1 = len1_sq.sqrt()
        n1 = (n1r[0] / len1, n1r[1] / len1, n1r[2] / len1)

        e2a = (p2[1][0] - p2[0][0], p2[1][1] - p2[0][1], p2[1][2] - p2[0][2])
        e2b = (p2[2][0] - p2[0][0], p2[2][1] - p2[0][1], p2[2][2] - p2[0][2])
        n2r = _decimal_cross(e2a, e2b)
        len2_sq = _decimal_dot(n2r, n2r)
        if len2_sq == zero:
            return False
        len2 = len2_sq.sqrt()
        n2 = (n2r[0] / len2, n2r[1] / len2, n2r[2] / len2)

        dot = _decimal_dot(n1, n2)
        if abs(dot) < D(COS_2DEG):
            return False

        # Dominant axis of n1
        an = (abs(n1[0]), abs(n1[1]), abs(n1[2]))
        if an[0] >= an[1] and an[0] >= an[2]:
            ui, vi, di = 1, 2, 0
        elif an[1] >= an[2]:
            ui, vi, di = 2, 0, 1
        else:
            ui, vi, di = 0, 1, 2

        a0 = p1[0]
        b0 = p2[0]
        subj = [(p[ui] - a0[ui], p[vi] - a0[vi]) for p in p1]
        clip = [(p[ui] - a0[ui], p[vi] - a0[vi]) for p in p2]

        # Ensure CCW clip
        cx0, cy0 = clip[0]
        cx1, cy1 = clip[1]
        cx2, cy2 = clip[2]
        if (cx1 - cx0) * (cy2 - cy0) - (cx1 - cx0) * (cy1 - cy0) == zero and False:
            pass
        if (cx1 - cx0) * (cy2 - cy0) - (cy1 - cy0) * (cx2 - cx0) < zero:
            clip = [clip[0], clip[2], clip[1]]

        poly = subj
        for i in range(3):
            ax, ay = clip[i]
            bx, by = clip[(i + 1) % 3]
            hnx = -(by - ay)
            hny = bx - ax
            hc = -(hnx * ax + hny * ay)
            poly = _decimal_clip_halfplane_2d(poly, hnx, hny, hc)
            if len(poly) < 3:
                return False

        # Exact linear signed distance from plane A point (du, dv, dd) to plane B:
        # sd(du, dv) = alpha*du + beta*dv + gamma
        n1_d = n1[di]
        alpha = n2[ui] - n2[di] * (n1[ui] / n1_d)
        beta = n2[vi] - n2[di] * (n1[vi] / n1_d)
        gamma = (
            n2[0] * (a0[0] - b0[0])
            + n2[1] * (a0[1] - b0[1])
            + n2[2] * (a0[2] - b0[2])
        )

        eps_d = D(eps)
        sds = [alpha * q[0] + beta * q[1] + gamma for q in poly]
        min_sep = min(sds)
        max_sep = max(sds)
        if min_sep > eps_d or max_sep < -eps_d:
            return False

        if min_sep < -eps_d:
            poly = _decimal_clip_halfplane_2d(poly, alpha, beta, gamma + eps_d)
            if len(poly) < 3:
                return False
        if max_sep > eps_d:
            poly = _decimal_clip_halfplane_2d(poly, -alpha, -beta, eps_d - gamma)
            if len(poly) < 3:
                return False

        area_2d = _decimal_poly_area_2d(poly)
        area_3d = area_2d / abs(n1_d)
        return area_3d > decimal.Decimal("1e-4")


# ---------------------------------------------------------------------------
# Flat 3D BVH for Zero-O(N^2) Broadphase
# ---------------------------------------------------------------------------

class _FlatBVH3D:
    """Iterative flat BVH over (u0, u1, v0, v1, d0, d1) with overflow-safe midpoints."""
    __slots__ = (
        "nu0", "nu1", "nv0", "nv1", "nd0", "nd1",
        "left", "right", "leaf_items", "root",
        "root_u0", "root_u1", "root_v0", "root_v1", "root_d0", "root_d1",
    )

    def __init__(
        self,
        items: list[int],
        tu0: list[float], tu1: list[float],
        tv0: list[float], tv1: list[float],
        td0: list[float], td1: list[float],
    ) -> None:
        self.nu0: list[float] = []
        self.nu1: list[float] = []
        self.nv0: list[float] = []
        self.nv1: list[float] = []
        self.nd0: list[float] = []
        self.nd1: list[float] = []
        self.left: list[int] = []
        self.right: list[int] = []
        self.leaf_items: list[list[int] | None] = []

        if not items:
            self.root = -1
            self.root_u0 = self.root_u1 = self.root_v0 = self.root_v1 = self.root_d0 = self.root_d1 = 0.0
            return

        # Precompute overflow-safe centroids
        mids_u = [tu0[i] * 0.5 + tu1[i] * 0.5 for i in items]
        mids_v = [tv0[i] * 0.5 + tv1[i] * 0.5 for i in items]
        mids_d = [td0[i] * 0.5 + td1[i] * 0.5 for i in items]
        work = list(range(len(items)))

        # Iterative build
        nu0 = self.nu0
        nu1 = self.nu1
        nv0 = self.nv0
        nv1 = self.nv1
        nd0 = self.nd0
        nd1 = self.nd1
        left = self.left
        right = self.right
        leaf_items = self.leaf_items

        def _alloc(b_u0: float, b_u1: float, b_v0: float, b_v1: float, b_d0: float, b_d1: float) -> int:
            idx = len(nu0)
            nu0.append(b_u0)
            nu1.append(b_u1)
            nv0.append(b_v0)
            nv1.append(b_v1)
            nd0.append(b_d0)
            nd1.append(b_d1)
            left.append(-1)
            right.append(-1)
            leaf_items.append(None)
            return idx

        # Stack of (start, end, parent_idx, is_right)
        stack: list[tuple[int, int, int, bool]] = [(0, len(work), -1, False)]
        self.root = -1

        while stack:
            lo, hi, parent, is_right = stack.pop()
            first = items[work[lo]]
            b_u0 = tu0[first]
            b_u1 = tu1[first]
            b_v0 = tv0[first]
            b_v1 = tv1[first]
            b_d0 = td0[first]
            b_d1 = td1[first]
            c_u0 = c_u1 = mids_u[work[lo]]
            c_v0 = c_v1 = mids_v[work[lo]]
            c_d0 = c_d1 = mids_d[work[lo]]
            for p in range(lo + 1, hi):
                wp = work[p]
                ti = items[wp]
                if tu0[ti] < b_u0: b_u0 = tu0[ti]
                if tu1[ti] > b_u1: b_u1 = tu1[ti]
                if tv0[ti] < b_v0: b_v0 = tv0[ti]
                if tv1[ti] > b_v1: b_v1 = tv1[ti]
                if td0[ti] < b_d0: b_d0 = td0[ti]
                if td1[ti] > b_d1: b_d1 = td1[ti]
                mu = mids_u[wp]
                mv = mids_v[wp]
                md = mids_d[wp]
                if mu < c_u0: c_u0 = mu
                if mu > c_u1: c_u1 = mu
                if mv < c_v0: c_v0 = mv
                if mv > c_v1: c_v1 = mv
                if md < c_d0: c_d0 = md
                if md > c_d1: c_d1 = md

            node = _alloc(b_u0, b_u1, b_v0, b_v1, b_d0, b_d1)
            if parent == -1:
                self.root = node
            elif is_right:
                right[parent] = node
            else:
                left[parent] = node

            count = hi - lo
            if count <= BVH_LEAF_MAX:
                leaf_items[node] = [items[work[p]] for p in range(lo, hi)]
                continue

            # Pick widest centroid extent axis safely
            ext_u = (c_u1 - c_u0) if math.isfinite(c_u1 - c_u0) else float("inf")
            ext_v = (c_v1 - c_v0) if math.isfinite(c_v1 - c_v0) else float("inf")
            ext_d = (c_d1 - c_d0) if math.isfinite(c_d1 - c_d0) else float("inf")

            if ext_u >= ext_v and ext_u >= ext_d:
                mids = mids_u
                split_val = c_u0 * 0.5 + c_u1 * 0.5
            elif ext_v >= ext_d:
                mids = mids_v
                split_val = c_v0 * 0.5 + c_v1 * 0.5
            else:
                mids = mids_d
                split_val = c_d0 * 0.5 + c_d1 * 0.5

            # In-place partition around split_val
            i_p, j_p = lo, hi - 1
            while i_p <= j_p:
                while i_p <= j_p and mids[work[i_p]] < split_val:
                    i_p += 1
                while i_p <= j_p and mids[work[j_p]] >= split_val:
                    j_p -= 1
                if i_p < j_p:
                    work[i_p], work[j_p] = work[j_p], work[i_p]
                    i_p += 1
                    j_p -= 1

            mid = i_p
            if mid <= lo or mid >= hi:
                # Degenerate split: force median index split
                mid = (lo + hi) >> 1

            stack.append((mid, hi, node, True))
            stack.append((lo, mid, node, False))

        r = self.root
        self.root_u0 = nu0[r]
        self.root_u1 = nu1[r]
        self.root_v0 = nv0[r]
        self.root_v1 = nv1[r]
        self.root_d0 = nd0[r]
        self.root_d1 = nd1[r]

    def query_box(
        self,
        qu0: float, qu1: float,
        qv0: float, qv1: float,
        qd0: float, qd1: float,
        eps: float,
        out_hits: list[int],
    ) -> None:
        if self.root == -1:
            return
        if (qu1 + eps < self.root_u0 or qu0 - eps > self.root_u1 or
            qv1 + eps < self.root_v0 or qv0 - eps > self.root_v1 or
            qd1 + eps < self.root_d0 or qd0 - eps > self.root_d1):
            return
        q_u0 = qu0 - eps
        q_u1 = qu1 + eps
        q_v0 = qv0 - eps
        q_v1 = qv1 + eps
        q_d0 = qd0 - eps
        q_d1 = qd1 + eps
        nu0 = self.nu0
        nu1 = self.nu1
        nv0 = self.nv0
        nv1 = self.nv1
        nd0 = self.nd0
        nd1 = self.nd1
        left = self.left
        right = self.right
        leaf_items = self.leaf_items

        stack = [self.root]
        while stack:
            n = stack.pop()
            if (q_u1 < nu0[n] or q_u0 > nu1[n] or
                q_v1 < nv0[n] or q_v0 > nv1[n] or
                q_d1 < nd0[n] or q_d0 > nd1[n]):
                continue
            li = leaf_items[n]
            if li is not None:
                out_hits.extend(li)
            else:
                stack.append(left[n])
                stack.append(right[n])

    def query_plane(
        self,
        qu0: float, qu1: float,
        qv0: float, qv1: float,
        qd0: float, qd1: float,
        eps: float,
        pn_u: float, pn_v: float, pn_d: float,
        pd_ref: float,
        plane_prune: bool,
        out_hits: list[int],
    ) -> None:
        """Query BVH with optional 6-mul exact-plane signed-distance pruning."""
        if self.root == -1:
            return
        q_u0 = qu0 - eps
        q_u1 = qu1 + eps
        q_v0 = qv0 - eps
        q_v1 = qv1 + eps
        q_d0 = qd0 - eps
        q_d1 = qd1 + eps
        if (q_u1 < self.root_u0 or q_u0 > self.root_u1 or
            q_v1 < self.root_v0 or q_v0 > self.root_v1 or
            q_d1 < self.root_d0 or q_d0 > self.root_d1):
            return

        nu0 = self.nu0
        nu1 = self.nu1
        nv0 = self.nv0
        nv1 = self.nv1
        nd0 = self.nd0
        nd1 = self.nd1
        left = self.left
        right = self.right
        leaf_items = self.leaf_items

        stack = [self.root]
        while stack:
            n = stack.pop()
            bu0 = nu0[n]; bu1 = nu1[n]
            if q_u1 < bu0 or q_u0 > bu1:
                continue
            bv0 = nv0[n]; bv1 = nv1[n]
            if q_v1 < bv0 or q_v0 > bv1:
                continue
            bd0 = nd0[n]; bd1 = nd1[n]
            if q_d1 < bd0 or q_d0 > bd1:
                continue
            if plane_prune:
                # Min/max signed distance of box corners to plane
                dmin = (
                    (pn_u * bu0 if pn_u >= 0.0 else pn_u * bu1)
                    + (pn_v * bv0 if pn_v >= 0.0 else pn_v * bv1)
                    + (pn_d * bd0 if pn_d >= 0.0 else pn_d * bd1)
                    - pd_ref
                )
                if dmin > eps:
                    continue
                dmax = (
                    (pn_u * bu1 if pn_u >= 0.0 else pn_u * bu0)
                    + (pn_v * bv1 if pn_v >= 0.0 else pn_v * bv0)
                    + (pn_d * bd1 if pn_d >= 0.0 else pn_d * bd0)
                    - pd_ref
                )
                if dmax < -eps:
                    continue
            li = leaf_items[n]
            if li is not None:
                out_hits.extend(li)
            else:
                stack.append(left[n])
                stack.append(right[n])


# ---------------------------------------------------------------------------
# glTF 2.0 Parsing & Transform Helpers
# ---------------------------------------------------------------------------

def _mat4_identity() -> list[float]:
    return [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]


def _mat4_mul(a: list[float], b: list[float]) -> list[float]:
    out = [0.0] * 16
    for r in range(4):
        ar0 = a[r * 4]
        ar1 = a[r * 4 + 1]
        ar2 = a[r * 4 + 2]
        ar3 = a[r * 4 + 3]
        for c in range(4):
            out[r * 4 + c] = ar0 * b[c] + ar1 * b[4 + c] + ar2 * b[8 + c] + ar3 * b[12 + c]
    return out


def _mat4_is_finite(m: list[float]) -> bool:
    for v in m:
        if not math.isfinite(v):
            return False
    return True


def _mat4_transform_pt(m: list[float], x: float, y: float, z: float) -> tuple[float, float, float]:
    return (
        m[0] * x + m[1] * y + m[2] * z + m[3],
        m[4] * x + m[5] * y + m[6] * z + m[7],
        m[8] * x + m[9] * y + m[10] * z + m[11],
    )


def _node_local_matrix(node: dict[str, Any]) -> tuple[list[float] | None, str | None]:
    if "matrix" in node:
        raw = node["matrix"]
        if not isinstance(raw, list) or len(raw) != 16:
            return None, "invalid node matrix length"
        vals: list[float] = []
        for v in raw:
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                return None, "non-numeric node matrix entry"
            fv = float(v)
            if not math.isfinite(fv):
                return None, "non-finite node matrix entry"
            vals.append(fv)
        # glTF matrix is column-major -> convert to row-major
        return [
            vals[0], vals[4], vals[8], vals[12],
            vals[1], vals[5], vals[9], vals[13],
            vals[2], vals[6], vals[10], vals[14],
            vals[3], vals[7], vals[11], vals[15],
        ], None

    tx = ty = tz = 0.0
    if "translation" in node:
        t = node["translation"]
        if not isinstance(t, list) or len(t) != 3:
            return None, "invalid translation"
        for v in t:
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
                return None, "non-finite translation"
        tx, ty, tz = float(t[0]), float(t[1]), float(t[2])

    sx = sy = sz = 1.0
    if "scale" in node:
        s = node["scale"]
        if not isinstance(s, list) or len(s) != 3:
            return None, "invalid scale"
        for v in s:
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
                return None, "non-finite scale"
        sx, sy, sz = float(s[0]), float(s[1]), float(s[2])

    qx = qy = qz = 0.0
    qw = 1.0
    if "rotation" in node:
        r = node["rotation"]
        if not isinstance(r, list) or len(r) != 4:
            return None, "invalid rotation quaternion"
        for v in r:
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
                return None, "non-finite rotation quaternion"
        qx, qy, qz, qw = float(r[0]), float(r[1]), float(r[2]), float(r[3])
        max_q = max(abs(qx), abs(qy), abs(qz), abs(qw))
        if max_q == 0.0 or not math.isfinite(max_q):
            return None, "zero-length or non-finite rotation quaternion"
        inv_m = 1.0 / max_q
        nx, ny, nz, nw = qx * inv_m, qy * inv_m, qz * inv_m, qw * inv_m
        qlen = math.sqrt(nx * nx + ny * ny + nz * nz + nw * nw)
        if qlen == 0.0 or not math.isfinite(qlen):
            return None, "degenerate rotation quaternion"
        inv_q = 1.0 / qlen
        qx, qy, qz, qw = nx * inv_q, ny * inv_q, nz * inv_q, nw * inv_q

    xx = qx * qx; yy = qy * qy; zz = qz * qz
    xy = qx * qy; xz = qx * qz; yz = qy * qz
    wx = qw * qx; wy = qw * qy; wz = qw * qz

    m = [
        (1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy - wz)) * sy,       (2.0 * (xz + wy)) * sz,       tx,
        (2.0 * (xy + wz)) * sx,       (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz - wx)) * sz,       ty,
        (2.0 * (xz - wy)) * sx,       (2.0 * (yz + wx)) * sy,       (1.0 - 2.0 * (xx + yy)) * sz, tz,
        0.0,                          0.0,                          0.0,                          1.0,
    ]
    if not _mat4_is_finite(m):
        return None, "non-finite composed TRS matrix"
    return m, None


def _read_accessor(
    gltf: dict[str, Any],
    bin_data: bytes,
    acc_idx: int,
    expected_types: set[str] | None = None,
    allowed_comp: set[int] | None = None,
) -> tuple[list[tuple[Any, ...]] | None, str | None]:
    accessors = gltf.get("accessors")
    if not isinstance(accessors, list) or not (0 <= acc_idx < len(accessors)):
        return None, f"accessor index {acc_idx} out of range"
    acc = accessors[acc_idx]
    if not isinstance(acc, dict):
        return None, f"accessor {acc_idx} is not an object"

    comp_type = acc.get("componentType")
    if not isinstance(comp_type, int) or comp_type not in COMP_FMT:
        return None, f"accessor {acc_idx} invalid componentType {comp_type}"
    if allowed_comp is not None and comp_type not in allowed_comp:
        return None, f"accessor {acc_idx} disallowed componentType {comp_type}"

    acc_type = acc.get("type")
    if not isinstance(acc_type, str) or acc_type not in TYPE_COUNT:
        return None, f"accessor {acc_idx} invalid type {acc_type}"
    if expected_types is not None and acc_type not in expected_types:
        return None, f"accessor {acc_idx} unexpected type {acc_type}"

    count = acc.get("count")
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        return None, f"accessor {acc_idx} invalid count {count}"

    fmt_ch, ch_size = COMP_FMT[comp_type]
    num_comp = TYPE_COUNT[acc_type]
    elem_size = ch_size * num_comp
    fmt = "<" + (fmt_ch * num_comp)
    unpack_from = struct.Struct(fmt).unpack_from

    out: list[tuple[Any, ...]] = []
    if "bufferView" in acc:
        bv_idx = acc["bufferView"]
        bvs = gltf.get("bufferViews")
        if not isinstance(bvs, list) or not isinstance(bv_idx, int) or not (0 <= bv_idx < len(bvs)):
            return None, f"accessor {acc_idx} invalid bufferView {bv_idx}"
        bv = bvs[bv_idx]
        if not isinstance(bv, dict):
            return None, f"bufferView {bv_idx} is not an object"
        bv_off = bv.get("byteOffset", 0)
        bv_len = bv.get("byteLength")
        if not isinstance(bv_off, int) or isinstance(bv_off, bool) or bv_off < 0:
            return None, f"bufferView {bv_idx} invalid byteOffset"
        if not isinstance(bv_len, int) or isinstance(bv_len, bool) or bv_len < 0:
            return None, f"bufferView {bv_idx} invalid byteLength"
        if bv_off + bv_len > len(bin_data):
            return None, f"bufferView {bv_idx} exceeds binary buffer length"

        acc_off = acc.get("byteOffset", 0)
        if not isinstance(acc_off, int) or isinstance(acc_off, bool) or acc_off < 0:
            return None, f"accessor {acc_idx} invalid byteOffset"

        stride = bv.get("byteStride", elem_size)
        if not isinstance(stride, int) or isinstance(stride, bool) or stride < elem_size:
            return None, f"bufferView {bv_idx} invalid byteStride {stride}"

        if count > 0:
            last_end = acc_off + (count - 1) * stride + elem_size
            if last_end > bv_len or bv_off + last_end > len(bin_data):
                return None, f"accessor {acc_idx} data exceeds bufferView/buffer bounds"

        base = bv_off + acc_off
        for i in range(count):
            out.append(unpack_from(bin_data, base + i * stride))
    else:
        zero_val = 0.0 if comp_type == 5126 else 0
        out = [(zero_val,) * num_comp for _ in range(count)]

    # Sparse override validation
    if "sparse" in acc:
        sparse = acc["sparse"]
        if not isinstance(sparse, dict):
            return None, f"accessor {acc_idx} invalid sparse object"
        scount = sparse.get("count")
        if not isinstance(scount, int) or isinstance(scount, bool) or scount < 0 or scount > count:
            return None, f"accessor {acc_idx} invalid sparse.count {scount}"
        if scount > 0:
            s_idx = sparse.get("indices")
            s_val = sparse.get("values")
            if not isinstance(s_idx, dict) or not isinstance(s_val, dict):
                return None, f"accessor {acc_idx} missing sparse.indices or sparse.values"
            bvs = gltf.get("bufferViews")
            if not isinstance(bvs, list):
                return None, f"accessor {acc_idx} missing bufferViews for sparse"

            ibv_i = s_idx.get("bufferView")
            icomp = s_idx.get("componentType")
            ioff = s_idx.get("byteOffset", 0)
            if not isinstance(ibv_i, int) or not (0 <= ibv_i < len(bvs)):
                return None, f"accessor {acc_idx} invalid sparse.indices.bufferView {ibv_i}"
            if not isinstance(icomp, int) or icomp not in (5121, 5123, 5125):
                return None, f"accessor {acc_idx} invalid sparse.indices.componentType {icomp}"
            if not isinstance(ioff, int) or isinstance(ioff, bool) or ioff < 0:
                return None, f"accessor {acc_idx} invalid sparse.indices.byteOffset"
            ibv = bvs[ibv_i]
            if not isinstance(ibv, dict):
                return None, f"sparse.indices bufferView {ibv_i} is not an object"
            ibv_off = ibv.get("byteOffset", 0)
            ibv_len = ibv.get("byteLength", -1)
            if not isinstance(ibv_off, int) or ibv_off < 0 or not isinstance(ibv_len, int) or ibv_len < 0:
                return None, f"sparse.indices bufferView {ibv_i} invalid bounds"
            ich, isz = COMP_FMT[icomp]
            if ioff + scount * isz > ibv_len or ibv_off + ioff + scount * isz > len(bin_data):
                return None, f"accessor {acc_idx} sparse.indices exceeds buffer bounds"
            i_unpack = struct.Struct("<" + ich).unpack_from

            vbv_i = s_val.get("bufferView")
            voff = s_val.get("byteOffset", 0)
            if not isinstance(vbv_i, int) or not (0 <= vbv_i < len(bvs)):
                return None, f"accessor {acc_idx} invalid sparse.values.bufferView {vbv_i}"
            if not isinstance(voff, int) or isinstance(voff, bool) or voff < 0:
                return None, f"accessor {acc_idx} invalid sparse.values.byteOffset"
            vbv = bvs[vbv_i]
            if not isinstance(vbv, dict):
                return None, f"sparse.values bufferView {vbv_i} is not an object"
            vbv_off = vbv.get("byteOffset", 0)
            vbv_len = vbv.get("byteLength", -1)
            if not isinstance(vbv_off, int) or vbv_off < 0 or not isinstance(vbv_len, int) or vbv_len < 0:
                return None, f"sparse.values bufferView {vbv_i} invalid bounds"
            if voff + scount * elem_size > vbv_len or vbv_off + voff + scount * elem_size > len(bin_data):
                return None, f"accessor {acc_idx} sparse.values exceeds buffer bounds"

            ibase = ibv_off + ioff
            vbase = vbv_off + voff
            for k in range(scount):
                target_i = i_unpack(bin_data, ibase + k * isz)[0]
                if not (0 <= target_i < count):
                    return None, f"accessor {acc_idx} sparse index {target_i} out of range [0, {count})"
                out[target_i] = unpack_from(bin_data, vbase + k * elem_size)

    return out, None


def _compute_normal_and_degen(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
) -> tuple[float, float, float, bool]:
    """Return unit normal (nx, ny, nz) and is_degenerate bool, overflow/underflow safe."""
    e1x = p1[0] - p0[0]; e1y = p1[1] - p0[1]; e1z = p1[2] - p0[2]
    e2x = p2[0] - p0[0]; e2y = p2[1] - p0[1]; e2z = p2[2] - p0[2]
    max_e = max(abs(e1x), abs(e1y), abs(e1z), abs(e2x), abs(e2y), abs(e2z))
    if max_e == 0.0 or not math.isfinite(max_e):
        return 0.0, 0.0, 0.0, True

    if max_e > HUGE_SCALE_THRESH or max_e < 1e-75:
        inv_e = 1.0 / max_e
        e1x *= inv_e; e1y *= inv_e; e1z *= inv_e
        e2x *= inv_e; e2y *= inv_e; e2z *= inv_e
        cx = e1y * e2z - e1z * e2y
        cy = e1z * e2x - e1x * e2z
        cz = e1x * e2y - e1y * e2x
        clen = math.sqrt(cx * cx + cy * cy + cz * cz)
        if clen == 0.0 or not math.isfinite(clen):
            return 0.0, 0.0, 0.0, True
        # Scaled area check: if huge scale, any non-collinear scaled area >> 1e-9
        if max_e > HUGE_SCALE_THRESH:
            is_degen = False
        else:
            is_degen = (0.5 * clen * max_e * max_e) <= DEGEN_AREA_THRESH
        inv_c = 1.0 / clen
        return cx * inv_c, cy * inv_c, cz * inv_c, is_degen

    cx = e1y * e2z - e1z * e2y
    cy = e1z * e2x - e1x * e2z
    cz = e1x * e2y - e1y * e2x
    clen = math.sqrt(cx * cx + cy * cy + cz * cz)
    if clen == 0.0 or not math.isfinite(clen):
        return 0.0, 0.0, 0.0, True
    if 0.5 * clen <= DEGEN_AREA_THRESH:
        return 0.0, 0.0, 0.0, True
    inv_c = 1.0 / clen
    return cx * inv_c, cy * inv_c, cz * inv_c, False


# ---------------------------------------------------------------------------
# Hierarchical Multi-Resolution Z-Fighting Detector (Zero-O(N^2))
# ---------------------------------------------------------------------------

def _detect_zfight_pairs_scene(
    tris: list[tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
        float, float, float,  # canonical unit normal (nx, ny, nz)
    ]],
    eps: float,
) -> int:
    """Detect coplanar overlapping triangle pairs in a single scene."""
    n_tris = len(tris)
    if n_tris < 2:
        return 0

    # Per dominant-axis bucket lists: (axis 0=x, 1=y, 2=z)
    axis_indices: list[list[int]] = [[], [], []]
    for i in range(n_tris):
        nx, ny, nz = tris[i][3], tris[i][4], tris[i][5]
        ax = abs(nx); ay = abs(ny); az = abs(nz)
        max_a = max(ax, ay, az)
        thresh = max_a * 0.92  # Covers 2-deg coplanarity cone around 45-deg ties
        if ax >= thresh:
            axis_indices[0].append(i)
        if ay >= thresh:
            axis_indices[1].append(i)
        if az >= thresh:
            axis_indices[2].append(i)

    seen_pairs: set[tuple[int, int]] = set()
    # Axis permutation: (ui, vi, di)
    axis_map = ((1, 2, 0), (2, 0, 1), (0, 1, 2))

    for axis in (0, 1, 2):
        idx_list = axis_indices[axis]
        m = len(idx_list)
        if m < 2:
            continue
        ui, vi, di = axis_map[axis]

        # Dense per-local-index arrays for fast BVH & pair tests
        gid: list[int] = idx_list
        tu0: list[float] = [0.0] * m
        tu1: list[float] = [0.0] * m
        tv0: list[float] = [0.0] * m
        tv1: list[float] = [0.0] * m
        td0: list[float] = [0.0] * m
        td1: list[float] = [0.0] * m
        tnu: list[float] = [0.0] * m
        tnv: list[float] = [0.0] * m
        tnd: list[float] = [0.0] * m
        t_huge: list[bool] = [False] * m
        t_cx0: list[int] = [0] * m
        t_cy0: list[int] = [0] * m

        levels: list[dict[tuple[int, int], list[int]]] = [
            {} for _ in range(MAX_HASH_LEVEL + 1)
        ]
        overflow: list[int] = []
        regular_list: list[int] = []

        floor = math.floor
        for li in range(m):
            tri = tris[gid[li]]
            p0, p1, p2 = tri[0], tri[1], tri[2]
            a_u, a_v, a_d = p0[ui], p0[vi], p0[di]
            b_u, b_v, b_d = p1[ui], p1[vi], p1[di]
            c_u, c_v, c_d = p2[ui], p2[vi], p2[di]

            u0 = a_u if a_u <= b_u else b_u
            if c_u < u0: u0 = c_u
            u1 = a_u if a_u >= b_u else b_u
            if c_u > u1: u1 = c_u

            v0 = a_v if a_v <= b_v else b_v
            if c_v < v0: v0 = c_v
            v1 = a_v if a_v >= b_v else b_v
            if c_v > v1: v1 = c_v

            d0 = a_d if a_d <= b_d else b_d
            if c_d < d0: d0 = c_d
            d1 = a_d if a_d >= b_d else b_d
            if c_d > d1: d1 = c_d

            tu0[li] = u0; tu1[li] = u1
            tv0[li] = v0; tv1[li] = v1
            td0[li] = d0; td1[li] = d1

            nu = tri[3 + ui]; nv = tri[3 + vi]; nd = tri[3 + di]
            if nd < 0.0:
                nu = -nu; nv = -nv; nd = -nd
            tnu[li] = nu; tnv[li] = nv; tnd[li] = nd

            max_c = max(abs(u0), abs(u1), abs(v0), abs(v1), abs(d0), abs(d1))
            if max_c > HUGE_SCALE_THRESH:
                t_huge[li] = True
                overflow.append(li)
                continue

            span_u = u1 - u0
            span_v = v1 - v0
            span = span_u if span_u >= span_v else span_v
            if span > MAX_REGULAR_SPAN or not math.isfinite(span):
                overflow.append(li)
                continue

            # Level where cell_size = 2^lvl >= span
            lvl = MIN_HASH_LEVEL
            if span > 1.0:
                lvl = min(MAX_HASH_LEVEL, math.ceil(math.log2(span)))
            inv_cs = 1.0 / (1 << lvl)
            cx0 = floor((u0 - eps) * inv_cs)
            cx1 = floor((u1 + eps) * inv_cs)
            cy0 = floor((v0 - eps) * inv_cs)
            cy1 = floor((v1 + eps) * inv_cs)
            # If spans too many cells (e.g. huge eps), route to overflow
            if (cx1 - cx0 + 1) * (cy1 - cy0 + 1) > 4:
                overflow.append(li)
                continue

            t_cx0[li] = cx0
            t_cy0[li] = cy0
            regular_list.append(li)
            lmap = levels[lvl]
            for cx in range(cx0, cx1 + 1):
                for cy in range(cy0, cy1 + 1):
                    key = (cx, cy)
                    bkt = lmap.get(key)
                    if bkt is None:
                        lmap[key] = [li]
                    else:
                        bkt.append(li)

        def _check_pair(li1: int, li2: int) -> None:
            g1 = gid[li1]; g2 = gid[li2]
            if g1 == g2:
                return
            pk = (g1, g2) if g1 < g2 else (g2, g1)
            if pk in seen_pairs:
                return

            # Fast 3D AABB reject
            if (tu1[li1] + eps < tu0[li2] or tu0[li1] - eps > tu1[li2] or
                tv1[li1] + eps < tv0[li2] or tv0[li1] - eps > tv1[li2] or
                td1[li1] + eps < td0[li2] or td0[li1] - eps > td1[li2]):
                return

            # Huge-scale exact Decimal narrowphase path
            if t_huge[li1] or t_huge[li2]:
                if _narrowphase_decimal(
                    (tris[g1][0], tris[g1][1], tris[g1][2]),
                    (tris[g2][0], tris[g2][1], tris[g2][2]),
                    eps,
                ):
                    seen_pairs.add(pk)
                return

            # Fast dot product check (normals are canonicalized nd >= 0)
            dot = tnu[li1] * tnu[li2] + tnv[li1] * tnv[li2] + tnd[li1] * tnd[li2]
            if abs(dot) < COS_2DEG:
                return

            # Put smaller-span triangle as A so shift origin a0 is on smaller tri
            sp1 = (tu1[li1] - tu0[li1]) + (tv1[li1] - tv0[li1])
            sp2 = (tu1[li2] - tu0[li2]) + (tv1[li2] - tv0[li2])
            if sp1 > sp2:
                li1, li2 = li2, li1
                g1, g2 = g2, g1

            t1 = tris[g1]; t2 = tris[g2]
            a0 = t1[0]; b0 = t2[0]
            au0 = a0[ui]; av0 = a0[vi]; ad0 = a0[di]
            subj = [
                (t1[0][ui] - au0, t1[0][vi] - av0),
                (t1[1][ui] - au0, t1[1][vi] - av0),
                (t1[2][ui] - au0, t1[2][vi] - av0),
            ]
            clip = [
                (t2[0][ui] - au0, t2[0][vi] - av0),
                (t2[1][ui] - au0, t2[1][vi] - av0),
                (t2[2][ui] - au0, t2[2][vi] - av0),
            ]
            poly = _clip_tri_2d(subj, clip)
            if len(poly) < 3:
                return

            # Exact signed distance from plane A point (du, dv, dd) to plane B
            nu1 = tnu[li1]; nv1 = tnv[li1]; nd1 = tnd[li1]
            nu2 = tnu[li2]; nv2 = tnv[li2]; nd2 = tnd[li2]
            inv_nd1 = 1.0 / nd1
            alpha = nu2 - nd2 * (nu1 * inv_nd1)
            beta = nv2 - nd2 * (nv1 * inv_nd1)
            gamma = nu2 * (au0 - b0[ui]) + nv2 * (av0 - b0[vi]) + nd2 * (ad0 - b0[di])

            min_sep = float("inf")
            max_sep = float("-inf")
            for qx, qy in poly:
                sd = alpha * qx + beta * qy + gamma
                if sd < min_sep: min_sep = sd
                if sd > max_sep: max_sep = sd

            if min_sep > eps or max_sep < -eps:
                return

            if min_sep < -eps:
                poly = _clip_poly_to_halfplane_2d(poly, alpha, beta, gamma + eps)
                if len(poly) < 3:
                    return
            if max_sep > eps:
                poly = _clip_poly_to_halfplane_2d(poly, -alpha, -beta, eps - gamma)
                if len(poly) < 3:
                    return

            area_3d = _poly_area_2d(poly) * abs(inv_nd1)
            if area_3d > AREA_THRESH:
                seen_pairs.add(pk)

        hits: list[int] = []
        bvh_cache: dict[tuple[int, int, int], _FlatBVH3D] = {}

        def _get_bvh(lvl: int, key: tuple[int, int], bkt: list[int]) -> _FlatBVH3D:
            ck = (lvl, key[0], key[1])
            bvh = bvh_cache.get(ck)
            if bvh is None:
                bvh = _FlatBVH3D(bkt, tu0, tu1, tv0, tv1, td0, td1)
                bvh_cache[ck] = bvh
            return bvh

        # 1. Self-cell checks (BVH when len(bkt) > 16)
        for lvl in range(MAX_HASH_LEVEL + 1):
            lmap = levels[lvl]
            if not lmap:
                continue
            for key, bkt in lmap.items():
                blen = len(bkt)
                if blen < 2:
                    continue
                kcx, kcy = key
                if blen <= BVH_LEAF_MAX:
                    for a in range(blen):
                        la = bkt[a]
                        acx = t_cx0[la]
                        acy = t_cy0[la]
                        for b in range(a + 1, blen):
                            lb = bkt[b]
                            if (acx if acx >= t_cx0[lb] else t_cx0[lb]) != kcx:
                                continue
                            if (acy if acy >= t_cy0[lb] else t_cy0[lb]) != kcy:
                                continue
                            _check_pair(la, lb)
                else:
                    bvh = _get_bvh(lvl, key, bkt)
                    for la in bkt:
                        acx = t_cx0[la]
                        acy = t_cy0[la]
                        hits.clear()
                        t1_a0 = tris[gid[la]][0]
                        pd_ref = tnu[la] * t1_a0[ui] + tnv[la] * t1_a0[vi] + tnd[la] * t1_a0[di]
                        bvh.query_plane(
                            tu0[la], tu1[la], tv0[la], tv1[la], td0[la], td1[la],
                            eps, tnu[la], tnv[la], tnd[la], pd_ref, True, hits,
                        )
                        for lb in hits:
                            if lb > la:
                                if (acx if acx >= t_cx0[lb] else t_cx0[lb]) != kcx:
                                    continue
                                if (acy if acy >= t_cy0[lb] else t_cy0[lb]) != kcy:
                                    continue
                                _check_pair(la, lb)

        # 2. Cross-level checks (fine cell vs coarser parent cell)
        non_empty_lvls = [lv for lv in range(MAX_HASH_LEVEL + 1) if levels[lv]]
        for idx_l, lvl in enumerate(non_empty_lvls):
            lmap = levels[lvl]
            for clvl in non_empty_lvls[idx_l + 1:]:
                cmap = levels[clvl]
                shift = clvl - lvl
                for key, bkt in lmap.items():
                    kcx, kcy = key
                    ckx = kcx >> shift
                    cky = kcy >> shift
                    ckey = (ckx, cky)
                    cbkt = cmap.get(ckey)
                    if cbkt is None:
                        continue
                    blen = len(bkt)
                    clen = len(cbkt)
                    if blen * clen <= BVH_PAIR_THRESH and clen <= BVH_LEAF_MAX:
                        for la in bkt:
                            acx = t_cx0[la]; acy = t_cy0[la]
                            if (acx if acx >= (ckx << shift) else (ckx << shift)) != kcx:
                                continue
                            if (acy if acy >= (cky << shift) else (cky << shift)) != kcy:
                                continue
                            acx_s = acx >> shift; acy_s = acy >> shift
                            for lb in cbkt:
                                if (acx_s if acx_s >= t_cx0[lb] else t_cx0[lb]) != ckx:
                                    continue
                                if (acy_s if acy_s >= t_cy0[lb] else t_cy0[lb]) != cky:
                                    continue
                                _check_pair(la, lb)
                    else:
                        # Build/cache BVH on larger bucket and query from smaller
                        if clen >= blen:
                            bvh = _get_bvh(clvl, ckey, cbkt)
                            cx_lo = ckx << shift
                            cy_lo = cky << shift
                            for la in bkt:
                                acx = t_cx0[la]; acy = t_cy0[la]
                                if (acx if acx >= cx_lo else cx_lo) != kcx:
                                    continue
                                if (acy if acy >= cy_lo else cy_lo) != kcy:
                                    continue
                                acx_s = acx >> shift; acy_s = acy >> shift
                                hits.clear()
                                t1_a0 = tris[gid[la]][0]
                                pd_ref = tnu[la] * t1_a0[ui] + tnv[la] * t1_a0[vi] + tnd[la] * t1_a0[di]
                                bvh.query_plane(
                                    tu0[la], tu1[la], tv0[la], tv1[la], td0[la], td1[la],
                                    eps, tnu[la], tnv[la], tnd[la], pd_ref, True, hits,
                                )
                                for lb in hits:
                                    if (acx_s if acx_s >= t_cx0[lb] else t_cx0[lb]) != ckx:
                                        continue
                                    if (acy_s if acy_s >= t_cy0[lb] else t_cy0[lb]) != cky:
                                        continue
                                    _check_pair(la, lb)
                        else:
                            bvh = _get_bvh(lvl, key, bkt)
                            cx_lo = ckx << shift
                            cy_lo = cky << shift
                            for lb in cbkt:
                                bcx = t_cx0[lb]; bcy = t_cy0[lb]
                                hits.clear()
                                t1_b0 = tris[gid[lb]][0]
                                pd_ref = tnu[lb] * t1_b0[ui] + tnv[lb] * t1_b0[vi] + tnd[lb] * t1_b0[di]
                                bvh.query_plane(
                                    tu0[lb], tu1[lb], tv0[lb], tv1[lb], td0[lb], td1[lb],
                                    eps, tnu[lb], tnv[lb], tnd[lb], pd_ref, True, hits,
                                )
                                for la in hits:
                                    acx = t_cx0[la]; acy = t_cy0[la]
                                    if (acx if acx >= cx_lo else cx_lo) != kcx:
                                        continue
                                    if (acy if acy >= cy_lo else cy_lo) != kcy:
                                        continue
                                    acx_s = acx >> shift; acy_s = acy >> shift
                                    if (acx_s if acx_s >= bcx else bcx) != ckx:
                                        continue
                                    if (acy_s if acy_s >= bcy else bcy) != cky:
                                        continue
                                    _check_pair(la, lb)

        # 3. Overflow (wide-span + huge-scale): wide-vs-wide & wide-vs-regular via _FlatBVH3D
        olen = len(overflow)
        if olen > 0:
            ov_bvh = _FlatBVH3D(overflow, tu0, tu1, tv0, tv1, td0, td1)
            # 3a. Wide-vs-wide
            if olen <= BVH_LEAF_MAX:
                for a in range(olen):
                    la = overflow[a]
                    for b in range(a + 1, olen):
                        _check_pair(la, overflow[b])
            else:
                for la in overflow:
                    hits.clear()
                    if t_huge[la]:
                        ov_bvh.query_box(
                            tu0[la], tu1[la], tv0[la], tv1[la], td0[la], td1[la],
                            eps, hits,
                        )
                    else:
                        t1_a0 = tris[gid[la]][0]
                        pd_ref = tnu[la] * t1_a0[ui] + tnv[la] * t1_a0[vi] + tnd[la] * t1_a0[di]
                        ov_bvh.query_plane(
                            tu0[la], tu1[la], tv0[la], tv1[la], td0[la], td1[la],
                            eps, tnu[la], tnv[la], tnd[la], pd_ref, False, hits,
                        )
                    for lb in hits:
                        if lb > la:
                            _check_pair(la, lb)

            # 3b. Wide-vs-regular (fast root bounds reject inline)
            ru0 = ov_bvh.root_u0 - eps; ru1 = ov_bvh.root_u1 + eps
            rv0 = ov_bvh.root_v0 - eps; rv1 = ov_bvh.root_v1 + eps
            rd0 = ov_bvh.root_d0 - eps; rd1 = ov_bvh.root_d1 + eps
            any_huge_ov = any(t_huge[x] for x in overflow)
            for la in regular_list:
                if (tu1[la] < ru0 or tu0[la] > ru1 or
                    tv1[la] < rv0 or tv0[la] > rv1 or
                    td1[la] < rd0 or td0[la] > rd1):
                    continue
                hits.clear()
                if any_huge_ov:
                    ov_bvh.query_box(
                        tu0[la], tu1[la], tv0[la], tv1[la], td0[la], td1[la],
                        eps, hits,
                    )
                else:
                    t1_a0 = tris[gid[la]][0]
                    pd_ref = tnu[la] * t1_a0[ui] + tnv[la] * t1_a0[vi] + tnd[la] * t1_a0[di]
                    ov_bvh.query_plane(
                        tu0[la], tu1[la], tv0[la], tv1[la], td0[la], td1[la],
                        eps, tnu[la], tnv[la], tnd[la], pd_ref, True, hits,
                    )
                for lb in hits:
                    _check_pair(la, lb)

    return len(seen_pairs)


# ---------------------------------------------------------------------------
# GLB File Auditor
# ---------------------------------------------------------------------------

def audit_glb_file(path: Path, eps: float) -> dict[str, Any]:
    res: dict[str, Any] = {
        "file": str(path),
        "nan_inf_vertices": 0,
        "degenerate_triangles": 0,
        "zfight_pairs": 0,
        "nonfinite_transforms": 0,
        "hierarchy_cycles": 0,
        "parse_errors": [],
    }
    try:
        data = path.read_bytes()
    except OSError as e:
        res["parse_errors"].append(f"read error: {e}")
        return res

    if len(data) < 20:
        res["parse_errors"].append("GLB file too short")
        return res

    magic, version, total_len = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        res["parse_errors"].append(f"invalid GLB magic: {hex(magic)}")
        return res
    if version != 2:
        res["parse_errors"].append(f"unsupported GLB version: {version}")
        return res
    if total_len > len(data):
        res["parse_errors"].append(f"truncated GLB: header={total_len}, actual={len(data)}")

    offset = 12
    gltf_json: dict[str, Any] | None = None
    bin_data = b""
    while offset + 8 <= len(data):
        clen, ctype = struct.unpack_from("<II", data, offset)
        offset += 8
        if offset + clen > len(data):
            res["parse_errors"].append(f"truncated GLB chunk {hex(ctype)}")
            break
        chunk = data[offset:offset + clen]
        offset += clen
        if ctype == GLB_CHUNK_JSON:
            try:
                gltf_json = json.loads(chunk.decode("utf-8"))
            except Exception as e:
                res["parse_errors"].append(f"invalid JSON chunk: {e}")
                return res
        elif ctype == GLB_CHUNK_BIN:
            bin_data = chunk

    if not isinstance(gltf_json, dict):
        res["parse_errors"].append("missing or invalid glTF JSON chunk")
        return res

    # Cache mesh primitives (positions, indices, prim_idx)
    meshes = gltf_json.get("meshes")
    if not isinstance(meshes, list):
        meshes = []
    mesh_cache: dict[int, list[tuple[int, list[tuple[float, float, float]], list[int]]]] = {}

    def _get_mesh(mesh_idx: int) -> list[tuple[int, list[tuple[float, float, float]], list[int]]]:
        if mesh_idx in mesh_cache:
            return mesh_cache[mesh_idx]
        if not (0 <= mesh_idx < len(meshes)):
            res["parse_errors"].append(f"mesh index {mesh_idx} out of range")
            mesh_cache[mesh_idx] = []
            return []
        mesh = meshes[mesh_idx]
        if not isinstance(mesh, dict):
            res["parse_errors"].append(f"mesh {mesh_idx} is not an object")
            mesh_cache[mesh_idx] = []
            return []
        prims_out: list[tuple[int, list[tuple[float, float, float]], list[int]]] = []
        prims = mesh.get("primitives")
        if not isinstance(prims, list):
            mesh_cache[mesh_idx] = []
            return []
        for pi, prim in enumerate(prims):
            if not isinstance(prim, dict):
                continue
            mode = prim.get("mode", 4)
            if mode != 4:  # TRIANGLES only
                continue
            attrs = prim.get("attributes")
            if not isinstance(attrs, dict) or "POSITION" not in attrs:
                continue
            pos_acc = attrs["POSITION"]
            if not isinstance(pos_acc, int):
                res["parse_errors"].append(f"mesh {mesh_idx} prim {pi} invalid POSITION accessor")
                continue
            positions, err = _read_accessor(
                gltf_json, bin_data, pos_acc,
                expected_types={"VEC3"}, allowed_comp={5126},
            )
            if err is not None or positions is None:
                res["parse_errors"].append(f"mesh {mesh_idx} prim {pi} POSITION: {err}")
                continue
            pos_f: list[tuple[float, float, float]] = [(float(p[0]), float(p[1]), float(p[2])) for p in positions]
            if "indices" in prim:
                ind_acc = prim["indices"]
                if not isinstance(ind_acc, int):
                    res["parse_errors"].append(f"mesh {mesh_idx} prim {pi} invalid indices accessor")
                    continue
                inds_raw, ierr = _read_accessor(
                    gltf_json, bin_data, ind_acc,
                    expected_types={"SCALAR"}, allowed_comp={5121, 5123, 5125},
                )
                if ierr is not None or inds_raw is None:
                    res["parse_errors"].append(f"mesh {mesh_idx} prim {pi} indices: {ierr}")
                    continue
                indices = [int(x[0]) for x in inds_raw]
                n_pos = len(pos_f)
                oor = False
                for ii in indices:
                    if ii < 0 or ii >= n_pos:
                        res["parse_errors"].append(
                            f"mesh {mesh_idx} prim {pi} vertex index {ii} out of range [0, {n_pos})"
                        )
                        oor = True
                        break
                if oor:
                    continue
            else:
                indices = list(range(len(pos_f)))
            prims_out.append((pi, pos_f, indices))
        mesh_cache[mesh_idx] = prims_out
        return prims_out

    nodes = gltf_json.get("nodes")
    if not isinstance(nodes, list):
        nodes = []

    nan_inf_keys: set[tuple[int, int, int, int]] = set()
    total_degen = 0
    total_zfight = 0
    total_dag_visits = 0
    visited_global: set[int] = set()
    hit_visit_cap = False

    def _audit_scene_roots(roots: list[Any]) -> None:
        nonlocal total_degen, total_zfight, total_dag_visits, hit_visit_cap
        scene_tris: list[tuple[
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            float, float, float,
        ]] = []
        active_path: set[int] = set()

        def _visit_iterative(start_node: int) -> None:
            nonlocal total_degen, total_dag_visits, hit_visit_cap
            # Frame: (node_idx, world_mat, state) where 0=enter, 1=exit
            stack: list[tuple[int, list[float], int]] = [(start_node, _mat4_identity(), 0)]
            while stack:
                n_idx, parent_mat, state = stack.pop()
                if state == 1:
                    active_path.discard(n_idx)
                    continue
                if not isinstance(n_idx, int) or not (0 <= n_idx < len(nodes)):
                    res["parse_errors"].append(f"node index {n_idx} out of range")
                    continue
                if n_idx in active_path:
                    res["hierarchy_cycles"] += 1
                    res["parse_errors"].append(f"hierarchy cycle detected at node {n_idx}")
                    continue
                total_dag_visits += 1
                if total_dag_visits > MAX_DAG_VISITS:
                    if not hit_visit_cap:
                        res["parse_errors"].append(f"DAG visit safety cap {MAX_DAG_VISITS} exceeded")
                        hit_visit_cap = True
                    continue

                node = nodes[n_idx]
                if not isinstance(node, dict):
                    res["parse_errors"].append(f"node {n_idx} is not an object")
                    continue

                local_mat, merr = _node_local_matrix(node)
                if merr is not None or local_mat is None:
                    res["nonfinite_transforms"] += 1
                    res["parse_errors"].append(f"node {n_idx} transform error: {merr}")
                    world_mat = parent_mat
                    transform_bad = True
                else:
                    world_mat = _mat4_mul(parent_mat, local_mat)
                    if not _mat4_is_finite(world_mat):
                        res["nonfinite_transforms"] += 1
                        res["parse_errors"].append(f"node {n_idx} non-finite composed world matrix")
                        world_mat = parent_mat
                        transform_bad = True
                    else:
                        transform_bad = False

                visited_global.add(n_idx)
                active_path.add(n_idx)
                stack.append((n_idx, world_mat, 1))

                if "mesh" in node and not transform_bad:
                    m_idx = node["mesh"]
                    if isinstance(m_idx, int):
                        prims = _get_mesh(m_idx)
                        for pi, pos_f, indices in prims:
                            # Transform vertices once per primitive instance
                            tpos: list[tuple[float, float, float]] = []
                            tbad: list[bool] = []
                            for vi, (vx, vy, vz) in enumerate(pos_f):
                                if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)):
                                    nan_inf_keys.add((n_idx, m_idx, pi, vi))
                                    tpos.append((0.0, 0.0, 0.0))
                                    tbad.append(True)
                                    continue
                                wx, wy, wz = _mat4_transform_pt(world_mat, vx, vy, vz)
                                if not (math.isfinite(wx) and math.isfinite(wy) and math.isfinite(wz)):
                                    nan_inf_keys.add((n_idx, m_idx, pi, vi))
                                    tpos.append((0.0, 0.0, 0.0))
                                    tbad.append(True)
                                else:
                                    tpos.append((wx, wy, wz))
                                    tbad.append(False)

                            n_ind = len(indices)
                            for k in range(0, n_ind - 2, 3):
                                i0 = indices[k]; i1 = indices[k + 1]; i2 = indices[k + 2]
                                if tbad[i0] or tbad[i1] or tbad[i2]:
                                    continue
                                p0 = tpos[i0]; p1 = tpos[i1]; p2 = tpos[i2]
                                nx, ny, nz, is_degen = _compute_normal_and_degen(p0, p1, p2)
                                if is_degen:
                                    total_degen += 1
                                else:
                                    scene_tris.append((p0, p1, p2, nx, ny, nz))

                children = node.get("children")
                if isinstance(children, list):
                    for ch in reversed(children):
                        if isinstance(ch, int):
                            stack.append((ch, world_mat, 0))
                        else:
                            res["parse_errors"].append(f"node {n_idx} invalid child {ch}")

        for r in roots:
            if isinstance(r, int):
                _visit_iterative(r)
            else:
                res["parse_errors"].append(f"invalid scene root node {r}")

        if scene_tris:
            total_zfight += _detect_zfight_pairs_scene(scene_tris, eps)

    scenes = gltf_json.get("scenes")
    if isinstance(scenes, list) and len(scenes) > 0:
        for sc in scenes:
            if isinstance(sc, dict):
                roots = sc.get("nodes", [])
                if isinstance(roots, list):
                    _audit_scene_roots(roots)
    else:
        # Sceneless fallback: sweep ALL unvisited nodes (audits all disjoint cycles)
        for ni in range(len(nodes)):
            if ni not in visited_global:
                _audit_scene_roots([ni])

    res["nan_inf_vertices"] = len(nan_inf_keys)
    res["degenerate_triangles"] = total_degen
    res["zfight_pairs"] = total_zfight
    return res


def audit_glb_dir(glb_dir: Path, eps: float) -> dict[str, Any]:
    if not glb_dir.exists() or not glb_dir.is_dir():
        return {
            "dir": str(glb_dir),
            "files": 0,
            "nan_inf_vertices": 0,
            "degenerate_triangles": 0,
            "zfight_pairs": 0,
            "nonfinite_transforms": 0,
            "hierarchy_cycles": 0,
            "parse_errors": [f"missing GLB directory: {glb_dir}"],
            "details": [],
        }
    files = sorted(glb_dir.rglob("*.glb"))
    details = [audit_glb_file(f, eps) for f in files]
    return {
        "dir": str(glb_dir),
        "files": len(files),
        "nan_inf_vertices": sum(d["nan_inf_vertices"] for d in details),
        "degenerate_triangles": sum(d["degenerate_triangles"] for d in details),
        "zfight_pairs": sum(d["zfight_pairs"] for d in details),
        "nonfinite_transforms": sum(d["nonfinite_transforms"] for d in details),
        "hierarchy_cycles": sum(d["hierarchy_cycles"] for d in details),
        "parse_errors": [f"{d['file']}: {e}" for d in details for e in d["parse_errors"]],
        "details": details,
    }


# ---------------------------------------------------------------------------
# Pure-Python Luau Lexer, Parser & Evaluator
# ---------------------------------------------------------------------------

_LUA_KEYWORDS = frozenset({
    "and", "break", "do", "else", "elseif", "end", "false", "for", "function",
    "goto", "if", "in", "local", "nil", "not", "or", "repeat", "return",
    "then", "true", "until", "while",
})

_LUA_MULTI_OPS = (
    "...", "..=", "//=", "+=", "-=", "*=", "/=", "%=", "^=",
    "==", "~=", "<=", ">=", "..", "//", "->", "::",
)


def _tokenize_luau(src: str) -> list[tuple[str, Any, int]]:
    tokens: list[tuple[str, Any, int]] = []
    n = len(src)
    i = 0
    line = 1
    while i < n:
        ch = src[i]
        if ch in " \t\r\f\v":
            i += 1
            continue
        if ch == "\n":
            line += 1
            i += 1
            continue

        # Comments
        if ch == "-" and i + 1 < n and src[i + 1] == "-":
            i += 2
            if i < n and src[i] == "[":
                eq = 0
                j = i + 1
                while j < n and src[j] == "=":
                    eq += 1
                    j += 1
                if j < n and src[j] == "[":
                    close = "]" + ("=" * eq) + "]"
                    end = src.find(close, j + 1)
                    if end == -1:
                        line += src.count("\n", j + 1)
                        i = n
                    else:
                        line += src.count("\n", j + 1, end)
                        i = end + len(close)
                    continue
            while i < n and src[i] != "\n":
                i += 1
            continue

        # Long bracket string
        if ch == "[":
            eq = 0
            j = i + 1
            while j < n and src[j] == "=":
                eq += 1
                j += 1
            if j < n and src[j] == "[":
                close = "]" + ("=" * eq) + "]"
                start = j + 1
                if start < n and src[start] == "\n":
                    start += 1
                    line += 1
                end = src.find(close, start)
                if end == -1:
                    raise SyntaxError(f"unterminated long string at line {line}")
                s = src[start:end]
                line += s.count("\n")
                tokens.append(("STR", s, line))
                i = end + len(close)
                continue

        # Quoted string
        if ch in ("'", '"'):
            quote = ch
            i += 1
            buf: list[str] = []
            while i < n and src[i] != quote:
                c = src[i]
                if c == "\\":
                    i += 1
                    if i >= n:
                        raise SyntaxError(f"unterminated escape at line {line}")
                    esc = src[i]
                    if esc == "n": buf.append("\n")
                    elif esc == "t": buf.append("\t")
                    elif esc == "r": buf.append("\r")
                    elif esc == "\\": buf.append("\\")
                    elif esc == '"': buf.append('"')
                    elif esc == "'": buf.append("'")
                    elif esc == "0": buf.append("\0")
                    elif esc == "\n":
                        buf.append("\n")
                        line += 1
                    else:
                        buf.append(esc)
                else:
                    if c == "\n":
                        line += 1
                    buf.append(c)
                i += 1
            if i >= n:
                raise SyntaxError(f"unterminated string at line {line}")
            i += 1
            tokens.append(("STR", "".join(buf), line))
            continue

        # Number
        if ch.isdigit() or (ch == "." and i + 1 < n and src[i + 1].isdigit()):
            start = i
            if src[i:i + 2] in ("0x", "0X"):
                i += 2
                while i < n and (src[i].isalnum() or src[i] == "_"):
                    i += 1
                raw = src[start:i].replace("_", "")
                tokens.append(("NUM", float(int(raw, 16)), line))
            elif src[i:i + 2] in ("0b", "0B"):
                i += 2
                while i < n and src[i] in "01_":
                    i += 1
                raw = src[start:i].replace("_", "")
                tokens.append(("NUM", float(int(raw, 2)), line))
            else:
                while i < n and (src[i].isdigit() or src[i] == "_"):
                    i += 1
                if i < n and src[i] == "." and (i + 1 >= n or src[i + 1] != "."):
                    i += 1
                    while i < n and (src[i].isdigit() or src[i] == "_"):
                        i += 1
                if i < n and src[i] in ("e", "E"):
                    i += 1
                    if i < n and src[i] in ("+", "-"):
                        i += 1
                    while i < n and (src[i].isdigit() or src[i] == "_"):
                        i += 1
                raw = src[start:i].replace("_", "")
                tokens.append(("NUM", float(raw), line))
            continue

        # Identifier / Keyword (contextual 'type' and 'export' stay ID!)
        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (src[i].isalnum() or src[i] == "_"):
                i += 1
            ident = src[start:i]
            if ident in _LUA_KEYWORDS:
                tokens.append(("KW", ident, line))
            else:
                tokens.append(("ID", ident, line))
            continue

        # Multi-char operators
        matched = False
        for op in _LUA_MULTI_OPS:
            if src.startswith(op, i):
                tokens.append(("OP", op, line))
                i += len(op)
                matched = True
                break
        if matched:
            continue

        tokens.append(("OP", ch, line))
        i += 1

    tokens.append(("EOF", None, line))
    return tokens


# --- Runtime types ---

class _MultiRet:
    __slots__ = ("values",)
    def __init__(self, values: tuple[Any, ...]) -> None:
        self.values = values


class _ReturnSignal(Exception):
    def __init__(self, values: list[Any]) -> None:
        self.values = values


class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


def _first_val(v: Any) -> Any:
    if isinstance(v, _MultiRet):
        return v.values[0] if v.values else None
    return v


def _expand_vals(items: list[Any]) -> list[Any]:
    out: list[Any] = []
    n = len(items)
    for i, item in enumerate(items):
        if isinstance(item, _MultiRet):
            if i == n - 1:
                out.extend(item.values)
            else:
                out.append(item.values[0] if item.values else None)
        else:
            out.append(item)
    return out


def _lua_truthy(v: Any) -> bool:
    v = _first_val(v)
    return v is not None and v is not False


def _safe_int(val: Any) -> int | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if not math.isfinite(val):
        return None
    try:
        return int(val)
    except (ValueError, OverflowError):
        return None


def _safe_num(val: Any) -> float:
    if isinstance(val, bool):
        return float("nan")
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val)
        except ValueError:
            return float("nan")
    return float("nan")


def _safe_pow(a: float, b: float) -> float:
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    if a < 0.0 and (not math.isfinite(b) or b != math.trunc(b)):
        return float("nan")
    try:
        r = a ** b
        if isinstance(r, complex):
            return float("nan")
        return float(r)
    except OverflowError:
        return math.copysign(float("inf"), 1.0) if a >= 0.0 else float("nan")
    except (ZeroDivisionError, ValueError):
        return float("nan")


def _safe_div(a: float, b: float) -> float:
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    if b == 0.0:
        if a == 0.0:
            return float("nan")
        return math.copysign(float("inf"), a) * (-1.0 if math.copysign(1.0, b) < 0.0 else 1.0)
    try:
        return float(a / b)
    except OverflowError:
        return math.copysign(float("inf"), a * b)


def _safe_idiv(a: float, b: float) -> float:
    q = _safe_div(a, b)
    if not math.isfinite(q):
        return q
    return float(math.floor(q))


def _safe_mod(a: float, b: float) -> float:
    if not math.isfinite(a) or math.isnan(b) or b == 0.0:
        return float("nan")
    if not math.isfinite(b):
        return a
    q = math.floor(a / b)
    return a - q * b


def _table_key(k: Any) -> tuple[str, Any] | None:
    if k is None:
        return None
    if isinstance(k, bool):
        return ("b", k)
    if isinstance(k, (int, float)):
        if math.isnan(k):
            return None
        if math.isfinite(k):
            try:
                ik = int(k)
                if k == ik:
                    return ("n", ik)
            except (ValueError, OverflowError):
                pass
        return ("n", float(k))
    if isinstance(k, str):
        return ("s", k)
    return ("o", id(k))


class _LuaTable:
    __slots__ = ("_data", "_raw_keys", "_meta")

    def __init__(self) -> None:
        self._data: dict[tuple[str, Any], Any] = {}
        self._raw_keys: dict[tuple[str, Any], Any] = {}
        self._meta: _LuaTable | None = None

    def get(self, key: Any) -> Any:
        tk = _table_key(key)
        if tk is None:
            return None
        return self._data.get(tk)

    def set(self, key: Any, val: Any) -> None:
        tk = _table_key(key)
        if tk is None:
            return
        if val is None:
            self._data.pop(tk, None)
            self._raw_keys.pop(tk, None)
        else:
            self._data[tk] = val
            self._raw_keys[tk] = key

    def length(self) -> int:
        i = 1
        while self._data.get(("n", i)) is not None:
            i += 1
        return i - 1

    def items_snapshot(self) -> list[tuple[Any, Any]]:
        return [(self._raw_keys[tk], v) for tk, v in list(self._data.items())]


class _LuaFunction:
    __slots__ = ("params", "has_vararg", "body", "env")

    def __init__(self, params: list[str], has_vararg: bool, body: list[Any], env: dict[str, Any]) -> None:
        self.params = params
        self.has_vararg = has_vararg
        self.body = body
        self.env = env


class _Env:
    __slots__ = ("vars", "parent")

    def __init__(self, parent: _Env | None = None) -> None:
        self.vars: dict[str, Any] = {}
        self.parent = parent

    def get(self, name: str) -> Any:
        cur: _Env | None = self
        while cur is not None:
            if name in cur.vars:
                return cur.vars[name]
            cur = cur.parent
        return None

    def set_local(self, name: str, val: Any) -> None:
        self.vars[name] = val

    def set(self, name: str, val: Any) -> None:
        cur: _Env | None = self
        while cur is not None:
            if name in cur.vars:
                cur.vars[name] = val
                return
            if cur.parent is None:
                cur.vars[name] = val
                return
            cur = cur.parent


# --- Lua pattern -> Python regex ---
_LUA_CHAR_CLASSES = {
    "a": r"A-Za-z",
    "A": r"^A-Za-z",
    "c": r"\x00-\x1f\x7f",
    "C": r"^\x00-\x1f\x7f",
    "d": r"0-9",
    "D": r"^0-9",
    "l": r"a-z",
    "L": r"^a-z",
    "p": r"!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~",
    "P": r"^!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~",
    "s": r"\s",
    "S": r"\S",
    "u": r"A-Z",
    "U": r"^A-Z",
    "w": r"A-Za-z0-9",
    "W": r"^A-Za-z0-9",
    "x": r"0-9A-Fa-f",
    "X": r"^0-9A-Fa-f",
}


def _lua_pattern_to_regex(pat: str) -> str:
    out: list[str] = []
    i = 0
    n = len(pat)
    if i < n and pat[i] == "^":
        out.append("^")
        i += 1
    while i < n:
        ch = pat[i]
        if ch == "$" and i == n - 1:
            out.append("$")
            i += 1
            break
        if ch == "%":
            i += 1
            if i >= n:
                out.append("%")
                break
            c2 = pat[i]
            if c2 in _LUA_CHAR_CLASSES:
                cls = _LUA_CHAR_CLASSES[c2]
                atom = f"[{cls}]" if c2 not in ("s", "S") else cls
            else:
                atom = re.escape(c2)
            i += 1
        elif ch == "[":
            i += 1
            buf = ["["]
            if i < n and pat[i] == "^":
                buf.append("^")
                i += 1
            first = True
            while i < n and (first or pat[i] != "]"):
                first = False
                c2 = pat[i]
                if c2 == "%" and i + 1 < n:
                    i += 1
                    c3 = pat[i]
                    if c3 in _LUA_CHAR_CLASSES and c3.islower():
                        cls = _LUA_CHAR_CLASSES[c3]
                        buf.append(cls)
                    elif c3 == "s":
                        buf.append(r"\s")
                    else:
                        buf.append(re.escape(c3))
                else:
                    if c2 in ("\\", "[", "]"):
                        buf.append("\\" + c2)
                    else:
                        buf.append(c2)
                i += 1
            if i < n and pat[i] == "]":
                i += 1
            buf.append("]")
            atom = "".join(buf)
        elif ch == ".":
            atom = "."
            i += 1
        elif ch in ("(", ")"):
            out.append(ch)
            i += 1
            continue
        else:
            atom = re.escape(ch)
            i += 1

        # Quantifier
        if i < n and pat[i] in ("*", "+", "?", "-"):
            q = pat[i]
            i += 1
            if q == "-":
                out.append(atom + "*?")
            else:
                out.append(atom + q)
        else:
            out.append(atom)
    return "".join(out)


# --- Parser (AST tuples) ---

class _LuauParser:
    def __init__(self, tokens: list[tuple[str, Any, int]]) -> None:
        self.toks = tokens
        self.pos = 0

    def peek(self, off: int = 0) -> tuple[str, Any, int]:
        idx = self.pos + off
        if idx >= len(self.toks):
            return self.toks[-1]
        return self.toks[idx]

    def next(self) -> tuple[str, Any, int]:
        t = self.peek()
        self.pos += 1
        return t

    def match(self, kind: str, val: Any = None) -> bool:
        t = self.peek()
        if t[0] == kind and (val is None or t[1] == val):
            self.pos += 1
            return True
        return False

    def expect(self, kind: str, val: Any = None) -> tuple[str, Any, int]:
        t = self.next()
        if t[0] != kind or (val is not None and t[1] != val):
            raise SyntaxError(f"expected {kind} {val!r}, got {t!r}")
        return t

    def _skip_generic_params(self) -> None:
        if not self.match("OP", "<"):
            return
        depth = 1
        while depth > 0 and self.peek()[0] != "EOF":
            t = self.next()
            if t == ("OP", "<", t[2]):
                depth += 1
            elif t == ("OP", ">", t[2]):
                depth -= 1

    def _skip_type(self) -> None:
        """Skip a Luau type annotation cleanly."""
        self._skip_single_type()
        while self.match("OP", "|") or self.match("OP", "&"):
            self._skip_single_type()

    def _skip_single_type(self) -> None:
        t = self.peek()
        if t[0] == "ID" and t[1] == "typeof":
            self.next()
            if self.match("OP", "("):
                depth = 1
                while depth > 0 and self.peek()[0] != "EOF":
                    tk = self.next()
                    if tk[0] == "OP" and tk[1] == "(":
                        depth += 1
                    elif tk[0] == "OP" and tk[1] == ")":
                        depth -= 1
        elif t[0] == "OP" and t[1] == "(":
            self.next()
            depth = 1
            while depth > 0 and self.peek()[0] != "EOF":
                tk = self.next()
                if tk[0] == "OP" and tk[1] == "(":
                    depth += 1
                elif tk[0] == "OP" and tk[1] == ")":
                    depth -= 1
            if self.match("OP", "->"):
                self._skip_type()
        elif t[0] == "OP" and t[1] == "{":
            self.next()
            depth = 1
            while depth > 0 and self.peek()[0] != "EOF":
                tk = self.next()
                if tk[0] == "OP" and tk[1] == "{":
                    depth += 1
                elif tk[0] == "OP" and tk[1] == "}":
                    depth -= 1
        elif t[0] in ("ID", "KW", "STR"):
            self.next()
            while self.match("OP", "."):
                if self.peek()[0] == "ID":
                    self.next()
            if self.peek()[0] == "OP" and self.peek()[1] == "<":
                self._skip_generic_params()
        elif t[0] == "OP" and t[1] == "...":
            self.next()
            if self.peek()[0] in ("ID", "OP"):
                self._skip_single_type()
        while self.match("OP", "?"):
            pass

    def _skip_type_decl(self) -> None:
        """Skip `type Name<T> = ...` or `export type Name<T> = ...`."""
        self.expect("ID", "type")
        self.expect("ID")
        if self.peek()[0] == "OP" and self.peek()[1] == "<":
            self._skip_generic_params()
        self.expect("OP", "=")
        self._skip_type()

    def parse_block(self, stop_kws: set[str] | None = None) -> list[Any]:
        stmts: list[Any] = []
        while self.peek()[0] != "EOF":
            t = self.peek()
            if t[0] == "KW" and stop_kws and t[1] in stop_kws:
                break
            if self.match("OP", ";"):
                continue
            stmt = self.parse_stmt()
            if stmt is not None:
                stmts.append(stmt)
        return stmts

    def parse_stmt(self) -> Any:
        t = self.peek()

        # Contextual Luau type declarations
        if t[0] == "ID" and t[1] == "export":
            t1 = self.peek(1)
            t2 = self.peek(2)
            t3 = self.peek(3)
            if t1[0] == "ID" and t1[1] == "type" and t2[0] == "ID" and t3[0] == "OP" and t3[1] in ("=", "<"):
                self.next()
                self._skip_type_decl()
                return None
        if t[0] == "ID" and t[1] == "type":
            t1 = self.peek(1)
            t2 = self.peek(2)
            if t1[0] == "ID" and t2[0] == "OP" and t2[1] in ("=", "<"):
                self._skip_type_decl()
                return None

        # Contextual continue
        if t[0] == "ID" and t[1] == "continue":
            # Only treat as continue statement when not followed by assignment/call/index
            t1 = self.peek(1)
            if t1[0] in ("EOF", "KW") or (t1[0] == "OP" and t1[1] in (";",)):
                self.next()
                return ("continue",)

        if t[0] == "KW":
            kw = t[1]
            if kw == "return":
                self.next()
                exprs: list[Any] = []
                if self.peek()[0] not in ("EOF", "KW") or self.peek()[1] in ("true", "false", "nil", "function", "not", "if"):
                    if not (self.peek()[0] == "OP" and self.peek()[1] == ";"):
                        exprs = self.parse_expr_list()
                self.match("OP", ";")
                return ("return", exprs)
            if kw == "break":
                self.next()
                return ("break",)
            if kw == "do":
                self.next()
                body = self.parse_block({"end"})
                self.expect("KW", "end")
                return ("do", body)
            if kw == "while":
                self.next()
                cond = self.parse_expr()
                self.expect("KW", "do")
                body = self.parse_block({"end"})
                self.expect("KW", "end")
                return ("while", cond, body)
            if kw == "repeat":
                self.next()
                body = self.parse_block({"until"})
                self.expect("KW", "until")
                cond = self.parse_expr()
                return ("repeat", body, cond)
            if kw == "if":
                return self.parse_if()
            if kw == "for":
                return self.parse_for()
            if kw == "local":
                return self.parse_local()
            if kw == "function":
                self.next()
                name = self.expect("ID")[1]
                path = [name]
                is_method = False
                while self.match("OP", "."):
                    path.append(self.expect("ID")[1])
                if self.match("OP", ":"):
                    path.append(self.expect("ID")[1])
                    is_method = True
                fn = self.parse_func_body(is_method)
                return ("funcdef", path, fn)

        # Assignment or call statement
        expr = self.parse_suffixed_expr()
        if self.peek()[0] == "OP" and self.peek()[1] in ("=", ","):
            lhs = [expr]
            while self.match("OP", ","):
                lhs.append(self.parse_suffixed_expr())
            self.expect("OP", "=")
            rhs = self.parse_expr_list()
            return ("assign", lhs, rhs)
        if self.peek()[0] == "OP" and self.peek()[1] in ("+=", "-=", "*=", "/=", "//=", "%=", "^=", "..="):
            op = self.next()[1][:-1]
            rhs_e = self.parse_expr()
            return ("aug_assign", op, expr, rhs_e)
        return ("expr_stmt", expr)

    def parse_if(self) -> Any:
        self.expect("KW", "if")
        branches: list[tuple[Any, list[Any]]] = []
        cond = self.parse_expr()
        self.expect("KW", "then")
        branches.append((cond, self.parse_block({"elseif", "else", "end"})))
        while self.match("KW", "elseif"):
            ec = self.parse_expr()
            self.expect("KW", "then")
            branches.append((ec, self.parse_block({"elseif", "else", "end"})))
        else_body: list[Any] = []
        if self.match("KW", "else"):
            else_body = self.parse_block({"end"})
        self.expect("KW", "end")
        return ("if", branches, else_body)

    def parse_for(self) -> Any:
        self.expect("KW", "for")
        first = self.expect("ID")[1]
        if self.match("OP", ":"):
            self._skip_type()
        if self.match("OP", "="):
            start = self.parse_expr()
            self.expect("OP", ",")
            stop = self.parse_expr()
            step = self.parse_expr() if self.match("OP", ",") else ("num", 1.0)
            self.expect("KW", "do")
            body = self.parse_block({"end"})
            self.expect("KW", "end")
            return ("for_num", first, start, stop, step, body)
        names = [first]
        while self.match("OP", ","):
            nm = self.expect("ID")[1]
            if self.match("OP", ":"):
                self._skip_type()
            names.append(nm)
        self.expect("KW", "in")
        iters = self.parse_expr_list()
        self.expect("KW", "do")
        body = self.parse_block({"end"})
        self.expect("KW", "end")
        return ("for_in", names, iters, body)

    def parse_local(self) -> Any:
        self.expect("KW", "local")
        if self.match("KW", "function"):
            name = self.expect("ID")[1]
            fn = self.parse_func_body(False)
            return ("local_func", name, fn)
        names: list[str] = []
        while True:
            names.append(self.expect("ID")[1])
            if self.match("OP", ":"):
                self._skip_type()
            if not self.match("OP", ","):
                break
        rhs: list[Any] = []
        if self.match("OP", "="):
            rhs = self.parse_expr_list()
        return ("local", names, rhs)

    def parse_func_body(self, is_method: bool) -> Any:
        if self.peek()[0] == "OP" and self.peek()[1] == "<":
            self._skip_generic_params()
        self.expect("OP", "(")
        params: list[str] = ["self"] if is_method else []
        has_vararg = False
        if not self.match("OP", ")"):
            while True:
                if self.match("OP", "..."):
                    has_vararg = True
                    if self.match("OP", ":"):
                        self._skip_type()
                    self.match("OP", ",")
                    break
                params.append(self.expect("ID")[1])
                if self.match("OP", ":"):
                    self._skip_type()
                if not self.match("OP", ","):
                    break
            self.expect("OP", ")")
        if self.match("OP", ":"):
            self._skip_type()
        body = self.parse_block({"end"})
        self.expect("KW", "end")
        return ("func", params, has_vararg, body)

    def parse_expr_list(self) -> list[Any]:
        out = [self.parse_expr()]
        while self.match("OP", ","):
            out.append(self.parse_expr())
        return out

    def parse_expr(self) -> Any:
        if self.peek()[0] == "KW" and self.peek()[1] == "if":
            return self.parse_if_expr()
        return self.parse_or()

    def parse_if_expr(self) -> Any:
        self.expect("KW", "if")
        cond = self.parse_expr()
        self.expect("KW", "then")
        a = self.parse_expr()
        branches = [(cond, a)]
        while self.match("KW", "elseif"):
            ec = self.parse_expr()
            self.expect("KW", "then")
            ea = self.parse_expr()
            branches.append((ec, ea))
        self.expect("KW", "else")
        eb = self.parse_expr()
        return ("if_expr", branches, eb)

    def parse_or(self) -> Any:
        left = self.parse_and()
        while self.match("KW", "or"):
            left = ("bin", "or", left, self.parse_and())
        return left

    def parse_and(self) -> Any:
        left = self.parse_cmp()
        while self.match("KW", "and"):
            left = ("bin", "and", left, self.parse_cmp())
        return left

    def parse_cmp(self) -> Any:
        left = self.parse_concat()
        while self.peek()[0] == "OP" and self.peek()[1] in ("<", ">", "<=", ">=", "~=", "=="):
            op = self.next()[1]
            left = ("bin", op, left, self.parse_concat())
        return left

    def parse_concat(self) -> Any:
        left = self.parse_add()
        if self.match("OP", ".."):
            return ("bin", "..", left, self.parse_concat())
        return left

    def parse_add(self) -> Any:
        left = self.parse_mul()
        while self.peek()[0] == "OP" and self.peek()[1] in ("+", "-"):
            op = self.next()[1]
            left = ("bin", op, left, self.parse_mul())
        return left

    def parse_mul(self) -> Any:
        left = self.parse_unary()
        while self.peek()[0] == "OP" and self.peek()[1] in ("*", "/", "//", "%"):
            op = self.next()[1]
            left = ("bin", op, left, self.parse_unary())
        return left

    def parse_unary(self) -> Any:
        t = self.peek()
        if (t[0] == "KW" and t[1] == "not") or (t[0] == "OP" and t[1] in ("-", "#")):
            op = self.next()[1]
            return ("un", op, self.parse_unary())
        return self.parse_pow()

    def parse_pow(self) -> Any:
        left = self.parse_cast()
        if self.match("OP", "^"):
            return ("bin", "^", left, self.parse_unary())
        return left

    def parse_cast(self) -> Any:
        expr = self.parse_suffixed_expr()
        while self.match("OP", "::"):
            self._skip_type()
        return expr

    def parse_suffixed_expr(self) -> Any:
        expr = self.parse_primary()
        while True:
            if self.match("OP", "."):
                key = self.expect("ID")[1]
                expr = ("index", expr, ("str", key))
            elif self.match("OP", "["):
                key = self.parse_expr()
                self.expect("OP", "]")
                expr = ("index", expr, key)
            elif self.match("OP", ":"):
                mname = self.expect("ID")[1]
                args = self.parse_call_args()
                expr = ("method_call", expr, mname, args)
            elif self.peek()[0] == "OP" and self.peek()[1] in ("(", "{") or self.peek()[0] == "STR":
                args = self.parse_call_args()
                expr = ("call", expr, args)
            else:
                break
        return expr

    def parse_call_args(self) -> list[Any]:
        if self.match("OP", "("):
            if self.match("OP", ")"):
                return []
            args = self.parse_expr_list()
            self.expect("OP", ")")
            return args
        if self.peek()[0] == "OP" and self.peek()[1] == "{":
            return [self.parse_table()]
        if self.peek()[0] == "STR":
            return [("str", self.next()[1])]
        raise SyntaxError(f"expected call args, got {self.peek()!r}")

    def parse_primary(self) -> Any:
        t = self.peek()
        if t[0] == "OP" and t[1] == "(":
            self.next()
            e = self.parse_expr()
            self.expect("OP", ")")
            return ("paren", e)
        if t[0] == "ID":
            self.next()
            return ("var", t[1])
        if t[0] == "NUM":
            self.next()
            return ("num", t[1])
        if t[0] == "STR":
            self.next()
            return ("str", t[1])
        if t[0] == "OP" and t[1] == "...":
            self.next()
            return ("vararg",)
        if t[0] == "OP" and t[1] == "{":
            return self.parse_table()
        if t[0] == "KW":
            kw = t[1]
            if kw == "nil":
                self.next(); return ("nil",)
            if kw == "true":
                self.next(); return ("bool", True)
            if kw == "false":
                self.next(); return ("bool", False)
            if kw == "function":
                self.next()
                return self.parse_func_body(False)
        raise SyntaxError(f"unexpected token {t!r}")

    def parse_table(self) -> Any:
        self.expect("OP", "{")
        fields: list[tuple[str, Any, Any]] = []
        while not self.match("OP", "}"):
            if self.match("OP", "["):
                k = self.parse_expr()
                self.expect("OP", "]")
                self.expect("OP", "=")
                v = self.parse_expr()
                fields.append(("kv", k, v))
            elif self.peek()[0] == "ID" and self.peek(1)[0] == "OP" and self.peek(1)[1] == "=":
                k = self.next()[1]
                self.next()
                v = self.parse_expr()
                fields.append(("kv", ("str", k), v))
            else:
                v = self.parse_expr()
                fields.append(("arr", None, v))
            if not (self.match("OP", ",") or self.match("OP", ";")):
                self.expect("OP", "}")
                break
        return ("table", fields)


# --- Evaluator ---

def _make_luau_globals() -> _Env:
    env = _Env()
    g = env.vars

    def _lua_type(v: Any) -> str:
        v = _first_val(v)
        if v is None: return "nil"
        if isinstance(v, bool): return "boolean"
        if isinstance(v, (int, float)): return "number"
        if isinstance(v, str): return "string"
        if isinstance(v, _LuaTable): return "table"
        if callable(v) or isinstance(v, _LuaFunction): return "function"
        return "userdata"

    def _ipairs(tbl: Any) -> _MultiRet:
        if not isinstance(tbl, _LuaTable):
            return _MultiRet((lambda _t, _i: None, None, 0))
        def _iter(_t: Any, idx: Any) -> Any:
            ii = _safe_int(idx)
            if ii is None:
                return None
            ni = ii + 1
            val = _t.get(ni) if isinstance(_t, _LuaTable) else None
            if val is None:
                return None
            return _MultiRet((ni, val))
        return _MultiRet((_iter, tbl, 0))

    def _pairs(tbl: Any) -> _MultiRet:
        if not isinstance(tbl, _LuaTable):
            return _MultiRet((lambda _t, _k: None, None, None))
        snap = tbl.items_snapshot()
        idx_box = [0]
        def _iter(_t: Any, _k: Any) -> Any:
            pos = idx_box[0]
            if pos >= len(snap):
                return None
            idx_box[0] = pos + 1
            k, v = snap[pos]
            return _MultiRet((k, v))
        return _MultiRet((_iter, tbl, None))

    def _next(tbl: Any, key: Any = None) -> Any:
        if not isinstance(tbl, _LuaTable):
            return None
        snap = tbl.items_snapshot()
        if not snap:
            return None
        if key is None:
            return _MultiRet(snap[0])
        tk = _table_key(key)
        for i, (k, _v) in enumerate(snap):
            if _table_key(k) == tk:
                if i + 1 < len(snap):
                    return _MultiRet(snap[i + 1])
                return None
        return None

    def _tostring(v: Any) -> str:
        v = _first_val(v)
        if v is None: return "nil"
        if isinstance(v, bool): return "true" if v else "false"
        if isinstance(v, float) and math.isfinite(v) and v == int(v):
            return str(int(v))
        return str(v)

    def _tonumber(v: Any, base: Any = None) -> float | None:
        v = _first_val(v)
        if isinstance(v, bool): return None
        if base is not None:
            b = _safe_int(base)
            if b is None or not (2 <= b <= 36) or not isinstance(v, str):
                return None
            try:
                return float(int(v.strip(), b))
            except ValueError:
                return None
        if isinstance(v, (int, float)): return float(v)
        if isinstance(v, str):
            try:
                return float(v.strip())
            except ValueError:
                return None
        return None

    def _select(idx: Any, *args: Any) -> Any:
        if idx == "#":
            return float(len(args))
        ii = _safe_int(idx)
        if ii is None:
            return None
        if ii < 0:
            ii = len(args) + ii + 1
        if ii < 1 or ii > len(args):
            return None
        return _MultiRet(args[ii - 1:])

    def _unpack(tbl: Any, i: Any = 1, j: Any = None) -> Any:
        if not isinstance(tbl, _LuaTable):
            return _MultiRet(())
        si = _safe_int(i)
        if si is None:
            return _MultiRet(())
        sj = tbl.length() if j is None else _safe_int(j)
        if sj is None or sj < si:
            return _MultiRet(())
        return _MultiRet(tuple(tbl.get(k) for k in range(si, sj + 1)))

    # math table
    mt = _LuaTable()
    def _m_guard1(fn):
        def _w(x: Any) -> float:
            fx = _safe_num(x)
            if math.isnan(fx):
                return float("nan")
            try:
                r = fn(fx)
                return float(r)
            except (ValueError, OverflowError):
                return float("nan")
        return _w

    def _m_guard2(fn):
        def _w(x: Any, y: Any) -> float:
            fx = _safe_num(x); fy = _safe_num(y)
            if math.isnan(fx) or math.isnan(fy):
                return float("nan")
            try:
                return float(fn(fx, fy))
            except (ValueError, OverflowError, ZeroDivisionError):
                return float("nan")
        return _w

    def _m_clamp(x: Any, lo: Any, hi: Any) -> float:
        fx = _safe_num(x); flo = _safe_num(lo); fhi = _safe_num(hi)
        if math.isnan(fx) or math.isnan(flo) or math.isnan(fhi):
            return float("nan")
        if fx < flo: return flo
        if fx > fhi: return fhi
        return fx

    def _m_log(x: Any, base: Any = None) -> float:
        fx = _safe_num(x)
        if math.isnan(fx) or fx < 0.0:
            return float("nan")
        if fx == 0.0:
            return float("-inf")
        try:
            if base is None:
                return math.log(fx)
            fb = _safe_num(base)
            if math.isnan(fb) or fb <= 0.0 or fb == 1.0:
                return float("nan")
            return math.log(fx, fb)
        except (ValueError, ZeroDivisionError):
            return float("nan")

    def _m_sqrt(x: Any) -> float:
        fx = _safe_num(x)
        if math.isnan(fx) or fx < 0.0:
            return float("nan")
        return math.sqrt(fx)

    def _m_floor(x: Any) -> float:
        fx = _safe_num(x)
        return float(math.floor(fx)) if math.isfinite(fx) else fx

    def _m_ceil(x: Any) -> float:
        fx = _safe_num(x)
        return float(math.ceil(fx)) if math.isfinite(fx) else fx

    def _m_round(x: Any) -> float:
        fx = _safe_num(x)
        if not math.isfinite(fx):
            return fx
        return float(math.floor(fx + 0.5)) if fx >= 0.0 else float(math.ceil(fx - 0.5))

    def _m_sign(x: Any) -> float:
        fx = _safe_num(x)
        if math.isnan(fx): return float("nan")
        if fx > 0.0: return 1.0
        if fx < 0.0: return -1.0
        return 0.0

    def _m_min(*args: Any) -> float:
        if not args: return float("inf")
        best = _safe_num(args[0])
        if math.isnan(best): return float("nan")
        for a in args[1:]:
            fa = _safe_num(a)
            if math.isnan(fa): return float("nan")
            if fa < best: best = fa
        return best

    def _m_max(*args: Any) -> float:
        if not args: return float("-inf")
        best = _safe_num(args[0])
        if math.isnan(best): return float("nan")
        for a in args[1:]:
            fa = _safe_num(a)
            if math.isnan(fa): return float("nan")
            if fa > best: best = fa
        return best

    for k, fn in [
        ("abs", _m_guard1(abs)),
        ("acos", _m_guard1(math.acos)),
        ("asin", _m_guard1(math.asin)),
        ("atan", _m_guard1(math.atan)),
        ("atan2", _m_guard2(math.atan2)),
        ("ceil", _m_ceil),
        ("clamp", _m_clamp),
        ("cos", _m_guard1(math.cos)),
        ("deg", _m_guard1(math.degrees)),
        ("exp", _m_guard1(math.exp)),
        ("floor", _m_floor),
        ("fmod", _m_guard2(math.fmod)),
        ("huge", float("inf")),
        ("ldexp", lambda x, e: math.ldexp(_safe_num(x), _safe_int(e) or 0) if math.isfinite(_safe_num(x)) and _safe_int(e) is not None else float("nan")),
        ("log", _m_log),
        ("log10", lambda x: _m_log(x, 10.0)),
        ("max", _m_max),
        ("min", _m_min),
        ("pi", math.pi),
        ("pow", lambda a, b: _safe_pow(_safe_num(a), _safe_num(b))),
        ("rad", _m_guard1(math.radians)),
        ("round", _m_round),
        ("sign", _m_sign),
        ("sin", _m_guard1(math.sin)),
        ("sqrt", _m_sqrt),
        ("tan", _m_guard1(math.tan)),
    ]:
        mt.set(k, fn)

    # table library
    tt = _LuaTable()
    def _table_insert(*args: Any) -> None:
        if len(args) < 2:
            return
        tbl = args[0]
        if not isinstance(tbl, _LuaTable):
            return
        if len(args) == 2:
            val = args[1]
            n = tbl.length()
            tbl.set(n + 1, val)
        else:
            pos_raw = args[1]
            val = args[2]
            pos = _safe_int(pos_raw)
            if pos is None:
                return
            n = tbl.length()
            if pos < 1:
                pos = 1
            for k in range(n, pos - 1, -1):
                tbl.set(k + 1, tbl.get(k))
            tbl.set(pos, val)

    def _table_remove(tbl: Any, pos_raw: Any = None) -> Any:
        if not isinstance(tbl, _LuaTable):
            return None
        n = tbl.length()
        if n == 0:
            return None
        pos = n if pos_raw is None else _safe_int(pos_raw)
        if pos is None or pos < 1 or pos > n:
            return None
        val = tbl.get(pos)
        for k in range(pos, n):
            tbl.set(k, tbl.get(k + 1))
        tbl.set(n, None)
        return val

    def _table_concat(tbl: Any, sep: Any = "", i: Any = 1, j: Any = None) -> str:
        if not isinstance(tbl, _LuaTable):
            return ""
        si = _safe_int(i)
        if si is None:
            return ""
        sj = tbl.length() if j is None else _safe_int(j)
        if sj is None or sj < si:
            return ""
        ssep = "" if sep is None else str(sep)
        return ssep.join(_tostring(tbl.get(k)) for k in range(si, sj + 1))

    def _table_clone(tbl: Any) -> Any:
        if not isinstance(tbl, _LuaTable):
            return tbl
        nt = _LuaTable()
        for k, v in tbl.items_snapshot():
            nt.set(k, v)
        return nt

    def _table_find(tbl: Any, val: Any, init: Any = 1) -> int | None:
        if not isinstance(tbl, _LuaTable):
            return None
        si = _safe_int(init)
        if si is None or si < 1:
            si = 1
        n = tbl.length()
        for k in range(si, n + 1):
            if tbl.get(k) == val:
                return k
        return None

    for k, fn in [
        ("insert", _table_insert),
        ("remove", _table_remove),
        ("concat", _table_concat),
        ("unpack", _unpack),
        ("clone", _table_clone),
        ("find", _table_find),
        ("clear", lambda t: (t._data.clear(), t._raw_keys.clear()) if isinstance(t, _LuaTable) else None),
    ]:
        tt.set(k, fn)

    # string library
    st = _LuaTable()
    def _str_find(s: Any, pat: Any, init: Any = 1, plain: Any = False) -> Any:
        if not isinstance(s, str) or not isinstance(pat, str):
            return None
        si = _safe_int(init)
        if si is None:
            return None
        if si < 0:
            si = len(s) + si + 1
        if si < 1:
            si = 1
        start0 = si - 1
        if start0 > len(s):
            return None
        if _lua_truthy(plain):
            idx = s.find(pat, start0)
            if idx == -1:
                return None
            return _MultiRet((idx + 1, idx + len(pat)))
        try:
            rx = re.compile(_lua_pattern_to_regex(pat), re.DOTALL)
        except re.error:
            idx = s.find(pat, start0)
            if idx == -1:
                return None
            return _MultiRet((idx + 1, idx + len(pat)))
        m = rx.search(s, start0)
        if m is None:
            return None
        res = [m.start() + 1, m.end()]
        if m.groups():
            res.extend(m.groups())
        return _MultiRet(tuple(res))

    def _str_sub(s: Any, i: Any, j: Any = -1) -> str:
        if not isinstance(s, str):
            return ""
        si = _safe_int(i); sj = _safe_int(j)
        if si is None or sj is None:
            return ""
        n = len(s)
        if si < 0: si = n + si + 1
        if sj < 0: sj = n + sj + 1
        if si < 1: si = 1
        if sj > n: sj = n
        if si > sj: return ""
        return s[si - 1:sj]

    for k, fn in [
        ("find", _str_find),
        ("sub", _str_sub),
        ("len", lambda s: len(s) if isinstance(s, str) else 0),
        ("lower", lambda s: s.lower() if isinstance(s, str) else ""),
        ("upper", lambda s: s.upper() if isinstance(s, str) else ""),
        ("rep", lambda s, n, sep="": (str(sep).join([str(s)] * max(0, _safe_int(n) or 0)))),
        ("reverse", lambda s: s[::-1] if isinstance(s, str) else ""),
        ("format", lambda fmt, *a: str(fmt) % a if a else str(fmt)),
    ]:
        st.set(k, fn)

    g["math"] = mt
    g["table"] = tt
    g["string"] = st
    g["type"] = _lua_type
    g["typeof"] = _lua_type
    g["ipairs"] = _ipairs
    g["pairs"] = _pairs
    g["next"] = _next
    g["tostring"] = _tostring
    g["tonumber"] = _tonumber
    g["select"] = _select
    g["unpack"] = _unpack
    g["rawget"] = lambda t, k: t.get(k) if isinstance(t, _LuaTable) else None
    g["rawset"] = lambda t, k, v: (t.set(k, v), t)[1] if isinstance(t, _LuaTable) else None
    g["rawequal"] = lambda a, b: a == b
    g["rawlen"] = lambda t: t.length() if isinstance(t, _LuaTable) else (len(t) if isinstance(t, str) else 0)
    g["assert"] = lambda v, msg="assertion failed": v if _lua_truthy(v) else (_ for _ in ()).throw(RuntimeError(str(msg)))
    g["error"] = lambda msg="error": (_ for _ in ()).throw(RuntimeError(str(msg)))
    g["print"] = lambda *a: None
    g["setmetatable"] = lambda t, m: (setattr(t, "_meta", m), t)[1] if isinstance(t, _LuaTable) else t
    g["getmetatable"] = lambda t: t._meta if isinstance(t, _LuaTable) else None
    g["pcall"] = lambda fn, *a: _pcall(fn, a)
    return env


def _pcall(fn: Any, args: tuple[Any, ...]) -> _MultiRet:
    try:
        r = _call_value(fn, list(args))
        if isinstance(r, _MultiRet):
            return _MultiRet((True,) + r.values)
        return _MultiRet((True, r))
    except Exception as e:
        return _MultiRet((False, str(e)))


def _call_value(fn: Any, args: list[Any]) -> Any:
    if isinstance(fn, _LuaFunction):
        fenv = _Env(fn.env)
        for i, p in enumerate(fn.params):
            fenv.set_local(p, args[i] if i < len(args) else None)
        if fn.has_vararg:
            fenv.set_local("...", tuple(args[len(fn.params):]))
        try:
            _exec_block(fn.body, fenv)
        except _ReturnSignal as rs:
            if not rs.values:
                return _MultiRet(())
            if len(rs.values) == 1:
                return rs.values[0]
            return _MultiRet(tuple(rs.values))
        return None
    if callable(fn):
        return fn(*args)
    raise TypeError(f"attempt to call non-function {type(fn).__name__}")


def _eval_expr(node: Any, env: _Env) -> Any:
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "str":
        return node[1]
    if kind == "bool":
        return node[1]
    if kind == "nil":
        return None
    if kind == "var":
        return env.get(node[1])
    if kind == "vararg":
        va = env.get("...")
        return _MultiRet(va) if isinstance(va, tuple) else None
    if kind == "paren":
        return _first_val(_eval_expr(node[1], env))
    if kind == "func":
        return _LuaFunction(node[1], node[2], node[3], env)
    if kind == "table":
        tbl = _LuaTable()
        arr_idx = 1
        fields = node[1]
        nf = len(fields)
        for i, (fk, k_node, v_node) in enumerate(fields):
            if fk == "arr":
                val = _eval_expr(v_node, env)
                if i == nf - 1 and isinstance(val, _MultiRet):
                    for mv in val.values:
                        tbl.set(arr_idx, mv)
                        arr_idx += 1
                else:
                    tbl.set(arr_idx, _first_val(val))
                    arr_idx += 1
            else:
                k = _first_val(_eval_expr(k_node, env))
                v = _first_val(_eval_expr(v_node, env))
                tbl.set(k, v)
        return tbl
    if kind == "index":
        obj = _first_val(_eval_expr(node[1], env))
        key = _first_val(_eval_expr(node[2], env))
        if isinstance(obj, _LuaTable):
            return obj.get(key)
        return None
    if kind == "call":
        fn = _first_val(_eval_expr(node[1], env))
        args = _expand_vals([_eval_expr(a, env) for a in node[2]])
        return _call_value(fn, args)
    if kind == "method_call":
        obj = _first_val(_eval_expr(node[1], env))
        mname = node[2]
        args = _expand_vals([_eval_expr(a, env) for a in node[3]])
        if isinstance(obj, _LuaTable):
            fn = obj.get(mname)
        elif isinstance(obj, str):
            st = env.get("string")
            fn = st.get(mname) if isinstance(st, _LuaTable) else None
        else:
            fn = None
        return _call_value(fn, [obj] + args)
    if kind == "if_expr":
        for c_node, e_node in node[1]:
            if _lua_truthy(_eval_expr(c_node, env)):
                return _first_val(_eval_expr(e_node, env))
        return _first_val(_eval_expr(node[2], env))
    if kind == "un":
        op = node[1]
        v = _first_val(_eval_expr(node[2], env))
        if op == "not":
            return not _lua_truthy(v)
        if op == "-":
            return -_safe_num(v)
        if op == "#":
            if isinstance(v, _LuaTable):
                return float(v.length())
            if isinstance(v, str):
                return float(len(v))
            return 0.0
    if kind == "bin":
        op = node[1]
        if op == "and":
            lv = _first_val(_eval_expr(node[2], env))
            return _first_val(_eval_expr(node[3], env)) if _lua_truthy(lv) else lv
        if op == "or":
            lv = _first_val(_eval_expr(node[2], env))
            return lv if _lua_truthy(lv) else _first_val(_eval_expr(node[3], env))
        lv = _first_val(_eval_expr(node[2], env))
        rv = _first_val(_eval_expr(node[3], env))
        if op == "..":
            ls = "" if lv is None else (str(int(lv)) if isinstance(lv, float) and math.isfinite(lv) and lv == int(lv) else str(lv))
            rs = "" if rv is None else (str(int(rv)) if isinstance(rv, float) and math.isfinite(rv) and rv == int(rv) else str(rv))
            return ls + rs
        if op == "==":
            return lv == rv
        if op == "~=":
            return lv != rv
        if op in ("<", ">", "<=", ">="):
            if isinstance(lv, str) and isinstance(rv, str):
                if op == "<": return lv < rv
                if op == ">": return lv > rv
                if op == "<=": return lv <= rv
                return lv >= rv
            fl = _safe_num(lv); fr = _safe_num(rv)
            if op == "<": return fl < fr
            if op == ">": return fl > fr
            if op == "<=": return fl <= fr
            return fl >= fr
        fl = _safe_num(lv); fr = _safe_num(rv)
        if op == "+": return fl + fr
        if op == "-": return fl - fr
        if op == "*": return fl * fr
        if op == "/": return _safe_div(fl, fr)
        if op == "//": return _safe_idiv(fl, fr)
        if op == "%": return _safe_mod(fl, fr)
        if op == "^": return _safe_pow(fl, fr)
    return None


def _assign_target(target: Any, val: Any, env: _Env) -> None:
    if target[0] == "var":
        env.set(target[1], val)
    elif target[0] == "index":
        obj = _first_val(_eval_expr(target[1], env))
        key = _first_val(_eval_expr(target[2], env))
        if isinstance(obj, _LuaTable):
            obj.set(key, val)


def _exec_block(stmts: list[Any], env: _Env) -> None:
    for st in stmts:
        kind = st[0]
        if kind == "local":
            names, rhs_nodes = st[1], st[2]
            vals = _expand_vals([_eval_expr(e, env) for e in rhs_nodes])
            for i, nm in enumerate(names):
                env.set_local(nm, vals[i] if i < len(vals) else None)
        elif kind == "local_func":
            fn = _LuaFunction(st[2][1], st[2][2], st[2][3], env)
            env.set_local(st[1], fn)
        elif kind == "funcdef":
            path, fn_node = st[1], st[2]
            fn = _LuaFunction(fn_node[1], fn_node[2], fn_node[3], env)
            if len(path) == 1:
                env.set(path[0], fn)
            else:
                cur = env.get(path[0])
                for seg in path[1:-1]:
                    cur = cur.get(seg) if isinstance(cur, _LuaTable) else None
                if isinstance(cur, _LuaTable):
                    cur.set(path[-1], fn)
        elif kind == "assign":
            lhs, rhs_nodes = st[1], st[2]
            vals = _expand_vals([_eval_expr(e, env) for e in rhs_nodes])
            for i, tgt in enumerate(lhs):
                _assign_target(tgt, vals[i] if i < len(vals) else None, env)
        elif kind == "aug_assign":
            op, tgt, rhs_node = st[1], st[2], st[3]
            cur_v = _first_val(_eval_expr(tgt, env))
            rv = _first_val(_eval_expr(rhs_node, env))
            res = _eval_expr(("bin", op, ("num", _safe_num(cur_v)), ("num", _safe_num(rv))), env) if op != ".." else (str(cur_v) + str(rv))
            _assign_target(tgt, res, env)
        elif kind == "expr_stmt":
            _eval_expr(st[1], env)
        elif kind == "return":
            vals = _expand_vals([_eval_expr(e, env) for e in st[1]])
            raise _ReturnSignal(vals)
        elif kind == "break":
            raise _BreakSignal()
        elif kind == "continue":
            raise _ContinueSignal()
        elif kind == "do":
            _exec_block(st[1], _Env(env))
        elif kind == "if":
            matched = False
            for cond_node, body in st[1]:
                if _lua_truthy(_eval_expr(cond_node, env)):
                    _exec_block(body, _Env(env))
                    matched = True
                    break
            if not matched and st[2]:
                _exec_block(st[2], _Env(env))
        elif kind == "while":
            cond_node, body = st[1], st[2]
            iters = 0
            while _lua_truthy(_eval_expr(cond_node, env)):
                iters += 1
                if iters > 1_000_000:
                    raise RuntimeError("while loop iteration limit exceeded")
                try:
                    _exec_block(body, _Env(env))
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    continue
        elif kind == "repeat":
            body, cond_node = st[1], st[2]
            iters = 0
            while True:
                iters += 1
                if iters > 1_000_000:
                    raise RuntimeError("repeat loop iteration limit exceeded")
                try:
                    _exec_block(body, _Env(env))
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    pass
                if _lua_truthy(_eval_expr(cond_node, env)):
                    break
        elif kind == "for_num":
            var_name, start_n, stop_n, step_n, body = st[1], st[2], st[3], st[4], st[5]
            cur = _safe_num(_first_val(_eval_expr(start_n, env)))
            stop = _safe_num(_first_val(_eval_expr(stop_n, env)))
            step = _safe_num(_first_val(_eval_expr(step_n, env)))
            if not (math.isfinite(cur) and math.isfinite(stop) and math.isfinite(step)) or step == 0.0:
                continue
            iters = 0
            while (cur <= stop) if step > 0.0 else (cur >= stop):
                iters += 1
                if iters > 1_000_000:
                    raise RuntimeError("numeric for loop iteration limit exceeded")
                lenv = _Env(env)
                lenv.set_local(var_name, cur)
                try:
                    _exec_block(body, lenv)
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    pass
                cur += step
        elif kind == "for_in":
            names, iter_nodes, body = st[1], st[2], st[3]
            ivals = _expand_vals([_eval_expr(e, env) for e in iter_nodes])
            iter_fn = ivals[0] if len(ivals) > 0 else None
            state = ivals[1] if len(ivals) > 1 else None
            ctrl = ivals[2] if len(ivals) > 2 else None
            iters = 0
            while True:
                iters += 1
                if iters > 1_000_000:
                    raise RuntimeError("generic for loop iteration limit exceeded")
                r = _call_value(iter_fn, [state, ctrl])
                rvals = list(r.values) if isinstance(r, _MultiRet) else [r]
                if not rvals or rvals[0] is None:
                    break
                ctrl = rvals[0]
                lenv = _Env(env)
                for i, nm in enumerate(names):
                    lenv.set_local(nm, rvals[i] if i < len(rvals) else None)
                try:
                    _exec_block(body, lenv)
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    continue


def _eval_luau(src: str) -> Any:
    toks = _tokenize_luau(src)
    parser = _LuauParser(toks)
    stmts = parser.parse_block()
    env = _make_luau_globals()
    try:
        _exec_block(stmts, env)
    except _ReturnSignal as rs:
        return rs.values[0] if rs.values else None
    return None


# ---------------------------------------------------------------------------
# Block Pack Face Z-Fighting & Bounds Audit
# ---------------------------------------------------------------------------

def _euler_yxz_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> list[list[float]]:
    rx = math.radians(rx_deg)
    ry = math.radians(ry_deg)
    rz = math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    # R = Ry * Rx * Rz (Roblox YXZ convention)
    return [
        [cy * cz + sy * sx * sz, -cy * sz + sy * sx * cz, sy * cx],
        [cx * sz,                 cx * cz,                -sx],
        [-sy * cz + cy * sx * sz, sy * sz + cy * sx * cz,  cy * cx],
    ]


def _mat3_vec(m: list[list[float]], v: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _block_faces(
    p: tuple[float, float, float],
    sz: tuple[float, float, float],
    r: tuple[float, float, float] | None,
) -> list[tuple[tuple[float, float, float], list[tuple[float, float, float]]]]:
    """Return 6 (normal, [4 world verts]) for an oriented Block part."""
    hx, hy, hz = sz[0] * 0.5, sz[1] * 0.5, sz[2] * 0.5
    rot = _euler_yxz_matrix(r[0], r[1], r[2]) if r is not None else None
    local_faces = [
        ((1.0, 0.0, 0.0), [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)]),
        ((-1.0, 0.0, 0.0), [(-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz), (-hx, -hy, -hz)]),
        ((0.0, 1.0, 0.0), [(-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz)]),
        ((0.0, -1.0, 0.0), [(-hx, -hy, hz), (-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz)]),
        ((0.0, 0.0, 1.0), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        ((0.0, 0.0, -1.0), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]),
    ]
    out: list[tuple[tuple[float, float, float], list[tuple[float, float, float]]]] = []
    px, py, pz = p
    for ln, lvs in local_faces:
        if rot is not None:
            wn = _mat3_vec(rot, ln)
            wvs = []
            for lv in lvs:
                rv = _mat3_vec(rot, lv)
                wvs.append((px + rv[0], py + rv[1], pz + rv[2]))
        else:
            wn = ln
            wvs = [(px + lv[0], py + lv[1], pz + lv[2]) for lv in lvs]
        out.append((wn, wvs))
    return out


def _face_to_2_tris(
    n: tuple[float, float, float],
    verts: list[tuple[float, float, float]],
) -> list[tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
    float, float, float,
]]:
    return [
        (verts[0], verts[1], verts[2], n[0], n[1], n[2]),
        (verts[0], verts[2], verts[3], n[0], n[1], n[2]),
    ]


def _check_block_pair_faces(
    f1: tuple[tuple[float, float, float], list[tuple[float, float, float]]],
    f2: tuple[tuple[float, float, float], list[tuple[float, float, float]]],
    eps: float,
) -> bool:
    n1, v1 = f1
    n2, v2 = f2
    dot = n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]
    if abs(dot) < COS_2DEG:
        return False
    # Dominant axis of n1
    ax, ay, az = abs(n1[0]), abs(n1[1]), abs(n1[2])
    if ax >= ay and ax >= az:
        ui, vi, di = 1, 2, 0
    elif ay >= az:
        ui, vi, di = 2, 0, 1
    else:
        ui, vi, di = 0, 1, 2
    a0 = v1[0]
    b0 = v2[0]
    dist = abs((b0[0] - a0[0]) * n1[0] + (b0[1] - a0[1]) * n1[1] + (b0[2] - a0[2]) * n1[2])
    if dist > eps:
        return False
    au0, av0 = a0[ui], a0[vi]
    poly = [(v[ui] - au0, v[vi] - av0) for v in v1]
    clip = [(v[ui] - au0, v[vi] - av0) for v in v2]
    # Ensure CCW clip quad
    cx0, cy0 = clip[0]; cx1, cy1 = clip[1]; cx2, cy2 = clip[2]
    if (cx1 - cx0) * (cy2 - cy0) - (cy1 - cy0) * (cx2 - cx0) < 0.0:
        clip = list(reversed(clip))
    for i in range(4):
        p_a = clip[i]
        p_b = clip[(i + 1) % 4]
        hnx = -(p_b[1] - p_a[1])
        hny = p_b[0] - p_a[0]
        hc = -(hnx * p_a[0] + hny * p_a[1])
        poly = _clip_poly_to_halfplane_2d(poly, hnx, hny, hc)
        if len(poly) < 3:
            return False
    area_3d = _poly_area_2d(poly) / abs(n1[di])
    return area_3d > AREA_THRESH


def _extract_vec3(tbl: Any) -> tuple[float, float, float] | None:
    if not isinstance(tbl, _LuaTable):
        return None
    x = tbl.get(1); y = tbl.get(2); z = tbl.get(3)
    if x is None or y is None or z is None:
        return None
    try:
        return (float(x), float(y), float(z))
    except (TypeError, ValueError):
        return None


def _extract_presets(val: Any) -> list[_LuaTable]:
    if not isinstance(val, _LuaTable):
        return []
    # Single top-level preset: { id = ..., parts = ... }
    if isinstance(val.get("parts"), _LuaTable):
        return [val]
    presets: list[_LuaTable] = []
    # Collect array-keyed first, then dict-keyed (preserving order)
    for _k, v in val.items_snapshot():
        if isinstance(v, _LuaTable) and isinstance(v.get("parts"), _LuaTable):
            presets.append(v)
    return presets


def audit_luau_file(path: Path, eps: float) -> dict[str, Any]:
    res: dict[str, Any] = {
        "file": str(path),
        "presets": 0,
        "parts": 0,
        "zfight_pairs": 0,
        "nonfinite_parts": 0,
        "oob_parts": 0,
        "non_positive_sizes": 0,
        "parse_errors": [],
    }
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        res["parse_errors"].append(f"read error: {e}")
        return res

    try:
        ret = _eval_luau(src)
    except Exception as e:
        res["parse_errors"].append(f"Luau eval error: {e}")
        return res

    presets = _extract_presets(ret)
    res["presets"] = len(presets)

    for preset in presets:
        parts_tbl = preset.get("parts")
        if not isinstance(parts_tbl, _LuaTable):
            continue
        block_list: list[list[tuple[tuple[float, float, float], list[tuple[float, float, float]]]]] = []
        n_parts = parts_tbl.length()
        for pi in range(1, n_parts + 1):
            pt = parts_tbl.get(pi)
            if not isinstance(pt, _LuaTable):
                continue
            res["parts"] += 1

            p_vec = _extract_vec3(pt.get("p"))
            sz_vec = _extract_vec3(pt.get("sz"))
            r_raw = pt.get("r")
            r_vec = _extract_vec3(r_raw) if r_raw is not None else None

            part_nonfinite = False
            if p_vec is None or not all(math.isfinite(c) for c in p_vec):
                part_nonfinite = True
            if sz_vec is None or not all(math.isfinite(c) for c in sz_vec):
                part_nonfinite = True
            if r_raw is not None and (r_vec is None or not all(math.isfinite(c) for c in r_vec)):
                part_nonfinite = True

            if part_nonfinite:
                res["nonfinite_parts"] += 1

            # Independent OOB check
            if p_vec is not None and all(math.isfinite(c) for c in p_vec):
                px, py, pz = p_vec
                if abs(px) > 40.0 or abs(pz) > 40.0 or py < -18.0 or py > 56.0:
                    res["oob_parts"] += 1

            # Independent non-positive size check
            sz_nonpos = False
            if sz_vec is not None and all(math.isfinite(c) for c in sz_vec):
                sx, sy, sz_z = sz_vec
                if sx <= 0.0 or sy <= 0.0 or sz_z <= 0.0:
                    res["non_positive_sizes"] += 1
                    sz_nonpos = True

            # Only finite, positive-size Block parts participate in face Z-fighting
            shape = pt.get("s")
            if (shape is None or shape == "Block") and not part_nonfinite and not sz_nonpos and p_vec is not None and sz_vec is not None:
                block_list.append(_block_faces(p_vec, sz_vec, r_vec))

        nb = len(block_list)
        for i in range(nb):
            fi_list = block_list[i]
            for j in range(i + 1, nb):
                fj_list = block_list[j]
                hit = False
                for fa in fi_list:
                    for fb in fj_list:
                        if _check_block_pair_faces(fa, fb, eps):
                            res["zfight_pairs"] += 1
                            hit = True
                            break
                    if hit:
                        break

    return res


def audit_blocks_dir(blocks_dir: Path, eps: float) -> dict[str, Any]:
    if not blocks_dir.exists() or not blocks_dir.is_dir():
        return {
            "dir": str(blocks_dir),
            "files": 0,
            "presets": 0,
            "parts": 0,
            "zfight_pairs": 0,
            "nonfinite_parts": 0,
            "oob_parts": 0,
            "non_positive_sizes": 0,
            "parse_errors": [f"missing blocks directory: {blocks_dir}"],
            "details": [],
        }
    files = sorted(blocks_dir.rglob("*.luau"))
    details = [audit_luau_file(f, eps) for f in files]
    return {
        "dir": str(blocks_dir),
        "files": len(files),
        "presets": sum(d["presets"] for d in details),
        "parts": sum(d["parts"] for d in details),
        "zfight_pairs": sum(d["zfight_pairs"] for d in details),
        "nonfinite_parts": sum(d["nonfinite_parts"] for d in details),
        "oob_parts": sum(d["oob_parts"] for d in details),
        "non_positive_sizes": sum(d["non_positive_sizes"] for d in details),
        "parse_errors": [f"{d['file']}: {e}" for d in details for e in d["parse_errors"]],
        "details": details,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="glTF 2.0 (.glb) & Luau block pack Z-fighting auditor")
    ap.add_argument("--glb-dir", type=Path, default=None, help="Directory containing .glb files")
    ap.add_argument("--blocks-dir", type=Path, default=None, help="Directory containing .luau block packs")
    ap.add_argument("--eps", type=float, default=DEFAULT_EPS, help="Coplanarity epsilon (default 1e-3)")
    ap.add_argument("--json", action="store_true", help="Emit JSON output on stdout")
    ap.add_argument("--strict", action="store_true", help="Exit 1 on any defect or error")
    ap.add_argument("--skip-glb", action="store_true", help="Skip GLB audit")
    ap.add_argument("--skip-blocks", action="store_true", help="Skip Luau block audit")
    args = ap.parse_args(argv)

    eps = args.eps if (math.isfinite(args.eps) and args.eps >= 0.0) else DEFAULT_EPS
    report: dict[str, Any] = {"eps": eps}
    has_defect = False

    if not args.skip_glb and args.glb_dir is not None:
        g_rep = audit_glb_dir(args.glb_dir, eps)
        report["glb"] = g_rep
        if (g_rep["nan_inf_vertices"] > 0 or g_rep["degenerate_triangles"] > 0 or
            g_rep["zfight_pairs"] > 0 or g_rep["nonfinite_transforms"] > 0 or
            g_rep["hierarchy_cycles"] > 0 or len(g_rep["parse_errors"]) > 0):
            has_defect = True
    elif not args.skip_glb and args.glb_dir is None:
        report["glb"] = None

    if not args.skip_blocks and args.blocks_dir is not None:
        b_rep = audit_blocks_dir(args.blocks_dir, eps)
        report["blocks"] = b_rep
        if (b_rep["zfight_pairs"] > 0 or b_rep["nonfinite_parts"] > 0 or
            b_rep["oob_parts"] > 0 or b_rep["non_positive_sizes"] > 0 or
            len(b_rep["parse_errors"]) > 0):
            has_defect = True
    elif not args.skip_blocks and args.blocks_dir is None:
        report["blocks"] = None

    report["has_defect"] = has_defect

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        if report.get("glb") is not None:
            gr = report["glb"]
            print(
                f"[GLB] files={gr['files']} zfight={gr['zfight_pairs']} "
                f"degen={gr['degenerate_triangles']} nan_inf={gr['nan_inf_vertices']} "
                f"bad_xform={gr['nonfinite_transforms']} cycles={gr['hierarchy_cycles']} "
                f"errors={len(gr['parse_errors'])}"
            )
        if report.get("blocks") is not None:
            br = report["blocks"]
            print(
                f"[BLOCKS] files={br['files']} presets={br['presets']} parts={br['parts']} "
                f"zfight={br['zfight_pairs']} nonfinite={br['nonfinite_parts']} "
                f"oob={br['oob_parts']} nonpos_sz={br['non_positive_sizes']} "
                f"errors={len(br['parse_errors'])}"
            )

    if args.strict and has_defect:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
