#!/usr/bin/env python3
"""Locked Deterministic Eval Harness v3 for `v3_luau_tycoon_suite`.

Pure-Python multi-module Luau evaluator + 3D structural, capsule-clearance,
anti-copy-paste 3D voxel-IoU, and procedural modularity referee for a full-game
Roblox Tycoon suite (`suite/init.luau` + >=4 required sibling `.luau` modules):
  - >=30 unique rooms (6+/tier across T1..T5, >=3 themes/tier, 50..220 parts/room)
  - >=5 Hero Hub Setpieces (60..240 parts each)

Scoring (0.0 - 10.0):
  - Multi-module require() + 30+5 coverage & valid schema: 1.5 pts
  - Zero coplanar oriented Block Z-fighting across all builds: 1.5 pts
  - Zero 3D solid overlap + 100% grounded support graph: 1.5 pts
  - Port deck support + player capsule doorway clearance + sockets/landing + tier mechanics: 1.5 pts
  - Continuous 3D voxel-IoU silhouette uniqueness (anti-copy-paste): 2.0 pts
  - Continuous architectural richness + setpiece quality + procedural reuse ratio: 2.0 pts
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import re
import sys
from collections import deque
from pathlib import Path

VALID_MATS = {
    "sand", "wood", "slate", "metal", "steel", "gold", "dark",
    "stone", "water", "leaf", "glass", "lantern", "accent", "anchor",
}
VALID_SHAPES = {"Block", "Cyl", "Ball", "Wedge"}
PORTS = [("N", 0.0, -29.0), ("S", 0.0, 29.0), ("E", 29.0, 0.0), ("W", -29.0, 0.0)]
NON_COLLIDABLE_MATS = {"water", "leaf", "glass", "lantern", "accent"}
MIN_SUBSTANTIVE_VOL = 0.02
MIN_SUBSTANTIVE_MAX_DIM = 0.3
MIN_ROOM_COLLIDABLE = 15
MIN_SETPIECE_COLLIDABLE = 20
MAX_PART_DIM = 200.0
HAIRLINE_MIN_MID_DIM = 0.10
TINY_NC_MAX_DIM = 1.0
TINY_NC_MAX_VOL = 0.25
TINY_NC_DEDUP_GRID = 1.5
MAX_TINY_NC_SUBSTANTIVE = 10
MAX_NC_SUBSTANTIVE_PER_BUILD = 15

_UNSET = object()


# --- Core pure-Python Luau VM with require("./..."), metatables, Vector3, CFrame ---
class _LuauTable(dict):
    def __init__(self, items=None):
        self._mt = None
        if isinstance(items, dict):
            super().__init__(items)
        else:
            super().__init__()
            if items:
                for k, v in items:
                    self[k] = v

    def length(self) -> int:
        n = 0
        while (n + 1) in self and self[n + 1] is not None:
            n += 1
        return n

    def raw_get(self, key, default=None):
        return super().get(key, default)

    def get_with_mt(self, key, default=None):
        if key in self:
            val = super().get(key)
            if val is not None:
                return val
        seen = set()
        mt = self._mt
        while isinstance(mt, _LuauTable) and id(mt) not in seen:
            seen.add(id(mt))
            idx = mt.raw_get("__index")
            if isinstance(idx, _LuauTable):
                if key in idx:
                    val = idx.raw_get(key)
                    if val is not None:
                        return val
                mt = idx._mt
            elif callable(idx):
                return idx(self, key)
            else:
                break
        return default

    def to_py(self):
        ln = self.length()
        if ln > 0 and all(isinstance(k, int) and 1 <= k <= ln for k in self.keys()):
            return [self[i].to_py() if isinstance(self[i], _LuauTable) else self[i] for i in range(1, ln + 1)]
        return {k: (v.to_py() if isinstance(v, _LuauTable) else v) for k, v in self.items()}


class _ReturnSig(Exception):
    def __init__(self, vals):
        self.vals = vals


class _BreakSig(Exception):
    pass


class _ContinueSig(Exception):
    pass


class _LuauError(Exception):
    def __init__(self, value):
        super().__init__(str(value))
        self.value = value


class _Vec3:
    __slots__ = ("X", "Y", "Z")

    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.X, self.Y, self.Z = float(x), float(y), float(z)

    @property
    def Magnitude(self):
        return math.sqrt(self.X * self.X + self.Y * self.Y + self.Z * self.Z)

    @property
    def Unit(self):
        m = self.Magnitude
        return _Vec3(self.X / m, self.Y / m, self.Z / m) if m > 1e-12 else _Vec3()

    def Dot(self, o):
        return self.X * o.X + self.Y * o.Y + self.Z * o.Z

    def Cross(self, o):
        return _Vec3(self.Y * o.Z - self.Z * o.Y, self.Z * o.X - self.X * o.Z, self.X * o.Y - self.Y * o.X)

    def Lerp(self, o, alpha):
        a = float(alpha)
        return _Vec3(self.X + (o.X - self.X) * a, self.Y + (o.Y - self.Y) * a, self.Z + (o.Z - self.Z) * a)

    def Abs(self):
        return _Vec3(abs(self.X), abs(self.Y), abs(self.Z))

    def Min(self, o):
        return _Vec3(min(self.X, o.X), min(self.Y, o.Y), min(self.Z, o.Z))

    def Max(self, o):
        return _Vec3(max(self.X, o.X), max(self.Y, o.Y), max(self.Z, o.Z))

    def __add__(self, o):
        return _Vec3(self.X + o.X, self.Y + o.Y, self.Z + o.Z)

    def __sub__(self, o):
        return _Vec3(self.X - o.X, self.Y - o.Y, self.Z - o.Z)

    def __neg__(self):
        return _Vec3(-self.X, -self.Y, -self.Z)

    def __mul__(self, o):
        if isinstance(o, _Vec3):
            return _Vec3(self.X * o.X, self.Y * o.Y, self.Z * o.Z)
        s = float(o)
        return _Vec3(self.X * s, self.Y * s, self.Z * s)

    def __rmul__(self, s):
        s = float(s)
        return _Vec3(self.X * s, self.Y * s, self.Z * s)

    def __truediv__(self, o):
        if isinstance(o, _Vec3):
            return _Vec3(self.X / o.X, self.Y / o.Y, self.Z / o.Z)
        s = float(o)
        return _Vec3(self.X / s, self.Y / s, self.Z / s)

    def __eq__(self, o):
        if isinstance(o, _Vec3):
            return self.X == o.X and self.Y == o.Y and self.Z == o.Z
        return False

    def __repr__(self):
        return f"{self.X}, {self.Y}, {self.Z}"


class _CFrame:
    __slots__ = ("pos", "r")  # r = 3x3 row-major

    def __init__(self, pos=(0.0, 0.0, 0.0), r=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))):
        self.pos = (float(pos[0]), float(pos[1]), float(pos[2]))
        self.r = r

    @property
    def Position(self):
        return _Vec3(*self.pos)

    @property
    def p(self):
        return _Vec3(*self.pos)

    @property
    def X(self): return self.pos[0]
    @property
    def Y(self): return self.pos[1]
    @property
    def Z(self): return self.pos[2]

    @property
    def RightVector(self):
        return _Vec3(self.r[0][0], self.r[1][0], self.r[2][0])

    @property
    def UpVector(self):
        return _Vec3(self.r[0][1], self.r[1][1], self.r[2][1])

    @property
    def LookVector(self):
        return _Vec3(-self.r[0][2], -self.r[1][2], -self.r[2][2])

    @staticmethod
    def new(*args):
        if len(args) == 0:
            return _CFrame()
        if len(args) == 1 and isinstance(args[0], _Vec3):
            v = args[0]
            return _CFrame((v.X, v.Y, v.Z))
        if len(args) == 2 and isinstance(args[0], _Vec3) and isinstance(args[1], _Vec3):
            pos, look = args[0], args[1]
            z = (pos - look)
            zm = z.Magnitude
            if zm < 1e-12:
                return _CFrame((pos.X, pos.Y, pos.Z))
            z = z / zm
            up = _Vec3(0.0, 1.0, 0.0)
            if abs(z.Dot(up)) > 0.999:
                up = _Vec3(0.0, 0.0, -1.0)
            x = up.Cross(z).Unit
            y = z.Cross(x)
            r = (
                (x.X, y.X, z.X),
                (x.Y, y.Y, z.Y),
                (x.Z, y.Z, z.Z),
            )
            return _CFrame((pos.X, pos.Y, pos.Z), r)
        if len(args) == 3:
            return _CFrame((args[0], args[1], args[2]))
        if len(args) == 12:
            x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22 = [float(a) for a in args]
            return _CFrame((x, y, z), ((r00, r01, r02), (r10, r11, r12), (r20, r21, r22)))
        return _CFrame((args[0], args[1], args[2]))

    @staticmethod
    def from_angles(rx=0.0, ry=0.0, rz=0.0):
        cx, sx = math.cos(rx), math.sin(rx)
        cy, sy = math.cos(ry), math.sin(ry)
        cz, sz = math.cos(rz), math.sin(rz)
        Rx = ((1.0, 0.0, 0.0), (0.0, cx, -sx), (0.0, sx, cx))
        Ry = ((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy))
        Rz = ((cz, -sz, 0.0), (sz, cz, 0.0), (0.0, 0.0, 1.0))
        def mm(a, b):
            return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))
        return _CFrame((0.0, 0.0, 0.0), mm(mm(Rx, Ry), Rz))

    def Inverse(self):
        r = self.r
        rt = tuple(tuple(r[j][i] for j in range(3)) for i in range(3))
        p = self.pos
        inv_p = (
            -(rt[0][0] * p[0] + rt[0][1] * p[1] + rt[0][2] * p[2]),
            -(rt[1][0] * p[0] + rt[1][1] * p[1] + rt[1][2] * p[2]),
            -(rt[2][0] * p[0] + rt[2][1] * p[1] + rt[2][2] * p[2]),
        )
        return _CFrame(inv_p, rt)

    def ToWorldSpace(self, cf):
        return self * cf

    def ToObjectSpace(self, cf):
        return self.Inverse() * cf

    def PointToWorldSpace(self, v):
        return self * v

    def VectorToWorldSpace(self, v):
        r = self.r
        return _Vec3(
            r[0][0] * v.X + r[0][1] * v.Y + r[0][2] * v.Z,
            r[1][0] * v.X + r[1][1] * v.Y + r[1][2] * v.Z,
            r[2][0] * v.X + r[2][1] * v.Y + r[2][2] * v.Z,
        )

    def __mul__(self, o):
        if isinstance(o, _Vec3):
            r = self.r
            return _Vec3(
                r[0][0] * o.X + r[0][1] * o.Y + r[0][2] * o.Z + self.pos[0],
                r[1][0] * o.X + r[1][1] * o.Y + r[1][2] * o.Z + self.pos[1],
                r[2][0] * o.X + r[2][1] * o.Y + r[2][2] * o.Z + self.pos[2],
            )
        if isinstance(o, _CFrame):
            a, b = self.r, o.r
            nr = tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))
            np = (
                a[0][0] * o.pos[0] + a[0][1] * o.pos[1] + a[0][2] * o.pos[2] + self.pos[0],
                a[1][0] * o.pos[0] + a[1][1] * o.pos[1] + a[1][2] * o.pos[2] + self.pos[1],
                a[2][0] * o.pos[0] + a[2][1] * o.pos[1] + a[2][2] * o.pos[2] + self.pos[2],
            )
            return _CFrame(np, nr)
        raise TypeError("Unsupported CFrame multiplication")

    def __add__(self, v):
        if isinstance(v, _Vec3):
            return _CFrame((self.pos[0] + v.X, self.pos[1] + v.Y, self.pos[2] + v.Z), self.r)
        raise TypeError("Unsupported CFrame addition")

    def __sub__(self, v):
        if isinstance(v, _Vec3):
            return _CFrame((self.pos[0] - v.X, self.pos[1] - v.Y, self.pos[2] - v.Z), self.r)
        raise TypeError("Unsupported CFrame subtraction")


_TOKEN_RE = re.compile(
    r"""
    (?P<WS>\s+)
  | (?P<LCOMMENT>--\[(?P<LCEQ>=*)\[[\s\S]*?\](?P=LCEQ)\])
  | (?P<COMMENT>--[^\n]*)
  | (?P<LSTR>\[(?P<LSEQ>=*)\[[\s\S]*?\](?P=LSEQ)\])
  | (?P<STR>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')
  | (?P<NUM>0[xX][0-9a-fA-F_]+|(?:\d[\d_]*\.(?:\d[\d_]*)?|\.\d[\d_]*|\d[\d_]*)(?:[eE][+-]?\d[\d_]*)?)
  | (?P<OP>\.\.\.|\.\.=|\.\.|//=|==|~=|<=|>=|//|::|->|\+=|-=|\*=|/=|%=|\^=|[+\-*/%^#<>(){}\[\];,:=.|&?])
  | (?P<ID>[A-Za-z_][A-Za-z0-9_]*)
    """,
    re.VERBOSE,
)

KEYWORDS = {
    "local", "function", "end", "return", "if", "then", "elseif", "else",
    "for", "in", "do", "while", "repeat", "until", "break", "and", "or",
    "not", "true", "false", "nil",
}

_STMT_START_KWS = {
    "local", "function", "end", "return", "if", "then", "elseif", "else",
    "for", "in", "do", "while", "repeat", "until", "break",
}


def _unescape_luau_str(raw: str) -> str:
    """Decode Luau string escape sequences without corrupting UTF-8."""
    out = []
    i = 0
    n = len(raw)
    simple = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", '"': '"', "'": "'", "a": "\a", "b": "\b", "f": "\f", "v": "\v", "0": "\0"}
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n:
            nxt = raw[i + 1]
            if nxt in simple:
                out.append(simple[nxt])
                i += 2
            elif nxt == "x" and i + 3 < n:
                try:
                    out.append(chr(int(raw[i + 2:i + 4], 16)))
                    i += 4
                except ValueError:
                    out.append(nxt)
                    i += 2
            elif nxt == "u" and i + 3 < n and raw[i + 2] == "{":
                end = raw.find("}", i + 3)
                if end != -1:
                    try:
                        out.append(chr(int(raw[i + 3:end], 16)))
                        i = end + 1
                        continue
                    except ValueError:
                        pass
                out.append(nxt)
                i += 2
            elif nxt.isdigit():
                j = i + 1
                while j < n and j < i + 4 and raw[j].isdigit():
                    j += 1
                out.append(chr(int(raw[i + 1:j])))
                i = j
            elif nxt == "\n":
                out.append("\n")
                i += 2
            else:
                out.append(nxt)
                i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _strip_block_comments(src: str) -> str:
    """Remove Luau block comments `--[[ ... ]]` and `--[=[ ... ]=]` while preserving strings."""
    out = []
    pos = 0
    n = len(src)
    while pos < n:
        m = _TOKEN_RE.match(src, pos)
        if not m:
            out.append(src[pos])
            pos += 1
            continue
        kind = m.lastgroup
        if kind == "LCOMMENT":
            out.append("\n" * m.group().count("\n"))
        else:
            out.append(m.group())
        pos = m.end()
    return "".join(out)


def _strip_type_decls(toks: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Strip top-level/statement-level `[export] type Name<...> = ...` across multiple lines."""
    out = []
    i = 0
    n = len(toks)
    while i < n:
        k, v = toks[i]
        # Match `export type ID` or `type ID` at statement boundary
        if not out:
            at_boundary = True
        else:
            pk, pv = out[-1]
            at_boundary = (
                pv in (";", "}", ")", "]")
                or (pk == "KW" and pv in ("then", "do", "else", "repeat", "end", "break", "true", "false", "nil"))
                or pk in ("NUM", "STR", "LSTR", "ID")
            )
        is_export_type = (
            k == "ID" and v == "export" and i + 2 < n
            and toks[i + 1] == ("ID", "type") and toks[i + 2][0] == "ID"
        )
        is_plain_type = (
            k == "ID" and v == "type" and i + 1 < n and toks[i + 1][0] == "ID"
            and i + 2 < n and toks[i + 2][1] in ("=", "<")
        )
        if is_export_type or (at_boundary and is_plain_type):
            i += 3 if is_export_type else 2
            # Optional generic params <T, U>
            if i < n and toks[i][1] == "<":
                gd = 0
                while i < n:
                    if toks[i][1] == "<":
                        gd += 1
                    elif toks[i][1] == ">":
                        gd -= 1
                        if gd == 0:
                            i += 1
                            break
                    i += 1
            if i < n and toks[i][1] == "=":
                i += 1
                depth = 0
                expect_cont = True
                while i < n and toks[i][0] != "EOF":
                    tk, tv = toks[i]
                    if tv in ("(", "{", "[", "<"):
                        depth += 1
                        expect_cont = False
                        i += 1
                    elif tv in (")", "}", "]", ">"):
                        if depth > 0:
                            depth -= 1
                            i += 1
                            expect_cont = False
                        else:
                            break
                    elif depth > 0:
                        i += 1
                    elif tv == ";":
                        i += 1
                        break
                    elif tv in ("|", "&", "->", "."):
                        expect_cont = True
                        i += 1
                    elif tv == "?":
                        expect_cont = False
                        i += 1
                    elif tk == "KW" and tv in _STMT_START_KWS:
                        break
                    elif tk == "KW" and tv in ("nil", "true", "false"):
                        expect_cont = False
                        i += 1
                    elif expect_cont:
                        expect_cont = False
                        i += 1
                        # Peek for another type qualifier like `?`, `|`, `&`, `->`, `.`, `<`
                        if i < n and toks[i][1] in ("?", "|", "&", "->", ".", "<", "(", "{"):
                            if toks[i][1] in ("|", "&", "->", "."):
                                expect_cont = True
                            elif toks[i][1] == "?":
                                i += 1
                                if i < n and toks[i][1] in ("|", "&", "->"):
                                    expect_cont = True
                    else:
                        # Check if next token continues a type (e.g. `export type A = B export type C = D` stops at `export`)
                        if tk == "ID" and tv == "export" and i + 1 < n and toks[i + 1] == ("ID", "type"):
                            break
                        if tk == "ID" and tv == "type" and i + 2 < n and toks[i + 1][0] == "ID" and toks[i + 2][1] in ("=", "<"):
                            break
                        break
                continue
        out.append(toks[i])
        i += 1
    return out


def _tokenize(src: str):
    toks = []
    pos = 0
    n = len(src)
    while pos < n:
        m = _TOKEN_RE.match(src, pos)
        if not m:
            raise SyntaxError(f"Unexpected char {src[pos]!r} at {pos}")
        pos = m.end()
        kind = m.lastgroup
        if kind in ("WS", "COMMENT", "LCOMMENT"):
            continue
        val = m.group()
        if kind == "ID" and val in KEYWORDS:
            kind = "KW"
        toks.append((kind, val))
    toks.append(("EOF", ""))
    return _strip_type_decls(toks)


class _Parser:
    def __init__(self, toks):
        self.toks = toks
        self.i = 0

    def peek(self, off=0):
        idx = min(self.i + off, len(self.toks) - 1)
        return self.toks[idx]

    def eat(self, kind=None, val=None):
        t = self.peek()
        if kind and t[0] != kind:
            raise SyntaxError(f"Expected {kind} got {t}")
        if val is not None and t[1] != val:
            raise SyntaxError(f"Expected {val!r} got {t}")
        self.i += 1
        return t

    def match(self, kind, val=None):
        t = self.peek()
        if t[0] == kind and (val is None or t[1] == val):
            self.i += 1
            return t
        return None

    def skip_generic_params(self):
        if self.peek()[0] == "OP" and self.peek()[1] == "<":
            depth = 0
            while self.peek()[0] != "EOF":
                _, v = self.peek()
                if v == "<":
                    depth += 1
                elif v == ">":
                    depth -= 1
                    self.i += 1
                    if depth == 0:
                        break
                    continue
                self.i += 1

    def skip_type_ann(self):
        if self.match("OP", ":"):
            self._consume_type_expr()

    def _consume_type_expr(self):
        expect_atom = True
        while self.peek()[0] != "EOF":
            k, v = self.peek()
            if expect_atom:
                if v in ("(", "{", "["):
                    opener = v
                    closer = {"(": ")", "{": "}", "[": "]"}[opener]
                    depth = 0
                    while self.peek()[0] != "EOF":
                        _, tv = self.peek()
                        if tv == opener:
                            depth += 1
                        elif tv == closer:
                            depth -= 1
                            self.i += 1
                            if depth == 0:
                                break
                            continue
                        self.i += 1
                    expect_atom = False
                elif k == "ID" or (k == "KW" and v in ("nil", "true", "false")):
                    self.i += 1
                    # Dotted path like Mod.Type
                    while self.match("OP", "."):
                        if self.peek()[0] == "ID":
                            self.i += 1
                    # Generic args like Array<number>
                    if self.peek()[0] == "OP" and self.peek()[1] == "<":
                        self.skip_generic_params()
                    expect_atom = False
                elif k in ("STR", "LSTR"):
                    self.i += 1
                    expect_atom = False
                elif v in ("|", "&"):
                    # Leading union/intersection bar
                    self.i += 1
                else:
                    break
            else:
                if v == "?":
                    self.i += 1
                elif v in ("|", "&", "->"):
                    self.i += 1
                    expect_atom = True
                else:
                    break

    def parse_block(self, stop_kws=("EOF",)):
        stmts = []
        while self.peek()[0] != "EOF" and not (self.peek()[0] == "KW" and self.peek()[1] in stop_kws):
            if self.match("OP", ";"):
                continue
            stmts.append(self.parse_stmt())
            self.match("OP", ";")
        return stmts

    def parse_stmt(self):
        k, v = self.peek()
        if k == "KW" and v == "local":
            self.eat("KW", "local")
            if self.match("KW", "function"):
                name = self.eat("ID")[1]
                params, body = self.parse_func_body()
                return ("local_func", name, params, body)
            names = [self.eat("ID")[1]]
            self.skip_type_ann()
            while self.match("OP", ","):
                names.append(self.eat("ID")[1])
                self.skip_type_ann()
            exprs = self.parse_expr_list() if self.match("OP", "=") else []
            return ("local", names, exprs)
        if k == "KW" and v == "function":
            self.eat("KW", "function")
            parts = [self.eat("ID")[1]]
            method = None
            while self.match("OP", "."):
                parts.append(self.eat("ID")[1])
            if self.match("OP", ":"):
                method = self.eat("ID")[1]
            params, body = self.parse_func_body()
            if method:
                params = ["self"] + params
                parts.append(method)
            return ("func_def", parts, params, body)
        if k == "KW" and v == "return":
            self.eat("KW", "return")
            if self.peek()[0] == "EOF" or self.peek()[1] in (";", "end", "else", "elseif", "until"):
                return ("return", [])
            return ("return", self.parse_expr_list())
        if k == "KW" and v == "if":
            self.eat("KW", "if")
            branches = []
            cond = self.parse_expr()
            self.eat("KW", "then")
            branches.append((cond, self.parse_block(("elseif", "else", "end"))))
            while self.match("KW", "elseif"):
                c = self.parse_expr()
                self.eat("KW", "then")
                branches.append((c, self.parse_block(("elseif", "else", "end"))))
            else_b = self.parse_block(("end",)) if self.match("KW", "else") else []
            self.eat("KW", "end")
            return ("if", branches, else_b)
        if k == "KW" and v == "for":
            self.eat("KW", "for")
            name = self.eat("ID")[1]
            self.skip_type_ann()
            if self.match("OP", "="):
                start = self.parse_expr()
                self.eat("OP", ",")
                stop = self.parse_expr()
                step = self.parse_expr() if self.match("OP", ",") else ("num", 1)
                self.eat("KW", "do")
                body = self.parse_block(("end",))
                self.eat("KW", "end")
                return ("for_num", name, start, stop, step, body)
            names = [name]
            while self.match("OP", ","):
                names.append(self.eat("ID")[1])
                self.skip_type_ann()
            self.eat("KW", "in")
            it = self.parse_expr_list()
            self.eat("KW", "do")
            body = self.parse_block(("end",))
            self.eat("KW", "end")
            return ("for_in", names, it, body)
        if k == "KW" and v == "while":
            self.eat("KW", "while")
            c = self.parse_expr()
            self.eat("KW", "do")
            body = self.parse_block(("end",))
            self.eat("KW", "end")
            return ("while", c, body)
        if k == "KW" and v == "repeat":
            self.eat("KW", "repeat")
            body = self.parse_block(("until",))
            self.eat("KW", "until")
            cond = self.parse_expr()
            return ("repeat", body, cond)
        if k == "KW" and v == "break":
            self.eat("KW", "break")
            return ("break",)
        if k == "ID" and v == "continue":
            nxt_k, nxt_v = self.peek(1)
            if nxt_k == "EOF" or nxt_v in (";", "end", "else", "elseif", "until") or (nxt_k == "KW" and nxt_v in _STMT_START_KWS):
                self.eat("ID", "continue")
                return ("continue",)
        if k == "KW" and v == "do":
            self.eat("KW", "do")
            body = self.parse_block(("end",))
            self.eat("KW", "end")
            return ("do", body)

        lhs = [self.parse_suffixed()]
        if self.peek()[0] == "OP" and self.peek()[1] in ("+=", "-=", "*=", "/=", "..=", "//=", "%=", "^="):
            op = self.eat("OP")[1][:-1]
            rhs = self.parse_expr()
            return ("aug_assign", lhs[0], op, rhs)
        while self.match("OP", ","):
            lhs.append(self.parse_suffixed())
        if self.match("OP", "="):
            rhs = self.parse_expr_list()
            return ("assign", lhs, rhs)
        return ("expr_stmt", lhs[0])

    def parse_func_body(self):
        self.skip_generic_params()
        self.eat("OP", "(")
        params = []
        if not self.match("OP", ")"):
            while True:
                if self.match("OP", "..."):
                    params.append("...")
                    self.skip_type_ann()
                else:
                    params.append(self.eat("ID")[1])
                    self.skip_type_ann()
                if not self.match("OP", ","):
                    break
            self.eat("OP", ")")
        self.skip_type_ann()
        body = self.parse_block(("end",))
        self.eat("KW", "end")
        return params, body

    def parse_expr_list(self):
        out = [self.parse_expr()]
        while self.match("OP", ","):
            out.append(self.parse_expr())
        return out

    def parse_expr(self):
        return self.parse_or()

    def parse_or(self):
        l = self.parse_and()
        while self.match("KW", "or"):
            l = ("binop", "or", l, self.parse_and())
        return l

    def parse_and(self):
        l = self.parse_cmp()
        while self.match("KW", "and"):
            l = ("binop", "and", l, self.parse_cmp())
        return l

    def parse_cmp(self):
        l = self.parse_concat()
        while self.peek()[0] == "OP" and self.peek()[1] in ("==", "~=", "<", ">", "<=", ">="):
            op = self.eat("OP")[1]
            l = ("binop", op, l, self.parse_concat())
        return l

    def parse_concat(self):
        l = self.parse_add()
        if self.match("OP", ".."):
            return ("binop", "..", l, self.parse_concat())
        return l

    def parse_add(self):
        l = self.parse_mul()
        while self.peek()[0] == "OP" and self.peek()[1] in ("+", "-"):
            op = self.eat("OP")[1]
            l = ("binop", op, l, self.parse_mul())
        return l

    def parse_mul(self):
        l = self.parse_unary()
        while self.peek()[0] == "OP" and self.peek()[1] in ("*", "/", "//", "%"):
            op = self.eat("OP")[1]
            l = ("binop", op, l, self.parse_unary())
        return l

    def parse_unary(self):
        k, v = self.peek()
        if (k == "KW" and v == "not") or (k == "OP" and v in ("-", "#")):
            self.i += 1
            return ("unop", v, self.parse_unary())
        return self.parse_pow()

    def parse_pow(self):
        l = self.parse_suffixed()
        if self.match("OP", "^"):
            return ("binop", "^", l, self.parse_unary())
        return l

    def parse_suffixed(self):
        node = self.parse_primary()
        while True:
            if self.match("OP", "."):
                node = ("attr", node, self.eat("ID")[1])
            elif self.match("OP", "["):
                idx = self.parse_expr()
                self.eat("OP", "]")
                node = ("index", node, idx)
            elif self.match("OP", ":"):
                mname = self.eat("ID")[1]
                args = self.parse_call_args()
                node = ("mcall", node, mname, args)
            elif self.match("OP", "::"):
                self._consume_type_expr()
            elif self.peek()[0] in ("STR", "LSTR") or self.peek()[1] in ("(", "{"):
                node = ("call", node, self.parse_call_args())
            else:
                break
        return node

    def parse_call_args(self):
        if self.match("OP", "("):
            if self.match("OP", ")"):
                return []
            args = self.parse_expr_list()
            self.eat("OP", ")")
            return args
        if self.peek()[1] == "{":
            return [self.parse_table()]
        return [self.parse_primary()]

    def parse_primary(self):
        k, v = self.peek()
        if k == "NUM":
            self.i += 1
            ns = v.replace("_", "")
            return ("num", int(ns, 16) if ns.lower().startswith("0x") else (float(ns) if ("." in ns or "e" in ns.lower()) else int(ns)))
        if k == "STR":
            self.i += 1
            return ("str", _unescape_luau_str(v[1:-1]))
        if k == "LSTR":
            self.i += 1
            m = re.match(r"^\[(=*)\[\n?([\s\S]*)\]\1\]$", v)
            return ("str", m.group(2) if m else "")
        if k == "KW":
            if v == "true": self.i += 1; return ("lit", True)
            if v == "false": self.i += 1; return ("lit", False)
            if v == "nil": self.i += 1; return ("lit", None)
            if v == "function":
                self.i += 1
                params, body = self.parse_func_body()
                return ("func", params, body)
            if v == "if":
                # Luau if-then-else expression
                self.eat("KW", "if")
                c = self.parse_expr()
                self.eat("KW", "then")
                t = self.parse_expr()
                elifs = []
                while self.match("KW", "elseif"):
                    ec = self.parse_expr()
                    self.eat("KW", "then")
                    elifs.append((ec, self.parse_expr()))
                self.eat("KW", "else")
                e = self.parse_expr()
                return ("if_expr", c, t, elifs, e)
        if k == "OP" and v == "...":
            self.i += 1
            return ("varargs",)
        if k == "OP" and v == "{":
            return self.parse_table()
        if k == "OP" and v == "(":
            self.eat("OP", "(")
            e = self.parse_expr()
            self.eat("OP", ")")
            return ("paren", e)
        if k == "ID":
            self.i += 1
            return ("var", v)
        raise SyntaxError(f"Unexpected token {k}:{v!r}")

    def parse_table(self):
        self.eat("OP", "{")
        fields = []
        while not self.match("OP", "}"):
            if self.match("OP", "["):
                k = self.parse_expr()
                self.eat("OP", "]")
                self.eat("OP", "=")
                fields.append(("kv", k, self.parse_expr()))
            elif self.peek()[0] == "ID" and self.peek(1)[1] == "=":
                k = self.eat("ID")[1]
                self.eat("OP", "=")
                fields.append(("kv", ("str", k), self.parse_expr()))
            else:
                fields.append(("arr", self.parse_expr()))
            if not (self.match("OP", ",") or self.match("OP", ";")):
                self.eat("OP", "}")
                break
        return ("table", fields)


class _Env:
    def __init__(self, parent=None, vals=None):
        self.parent = parent
        self.vars = dict(vals or {})

    def get(self, name):
        e = self
        while e is not None:
            if name in e.vars:
                return e.vars[name]
            e = e.parent
        return None

    def set_existing(self, name, val):
        e = self
        while e is not None:
            if name in e.vars:
                e.vars[name] = val
                return
            e = e.parent
        self.vars[name] = val


def _lua_pat_to_re(pat: str) -> str:
    """Translate common Lua string patterns to Python regex."""
    cls_map = {
        "a": "A-Za-z", "A": "^A-Za-z",
        "c": "\\x00-\\x1f\\x7f", "C": "^\\x00-\\x1f\\x7f",
        "d": "0-9", "D": "^0-9",
        "l": "a-z", "L": "^a-z",
        "p": re.escape("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"),
        "s": "\\s", "S": "\\S",
        "u": "A-Z", "U": "^A-Z",
        "w": "A-Za-z0-9", "W": "^A-Za-z0-9",
        "x": "0-9A-Fa-f", "X": "^0-9A-Fa-f",
        "z": "\\x00", "Z": "^\\x00",
    }
    out = []
    i = 0
    n = len(pat)
    in_bracket = False
    while i < n:
        ch = pat[i]
        if ch == "%" and i + 1 < n:
            nxt = pat[i + 1]
            if nxt in cls_map:
                mapped = cls_map[nxt]
                if in_bracket:
                    out.append(mapped)
                else:
                    out.append(f"[{mapped}]")
            else:
                out.append(re.escape(nxt))
            i += 2
        elif ch == "[" and not in_bracket:
            in_bracket = True
            out.append("[")
            i += 1
        elif ch == "]" and in_bracket:
            in_bracket = False
            out.append("]")
            i += 1
        elif not in_bracket and ch == "-" and out:
            # Lua lazy quantifier `-`
            prev = out[-1]
            if prev.startswith("[") or prev in (".", ")") or len(prev) == 1 or prev.startswith("\\"):
                out.append("*?")
            else:
                out.append("-")
            i += 1
        elif not in_bracket and ch in ("+", "*", "?", "^", "$", "(", ")", "."):
            out.append(ch)
            i += 1
        else:
            out.append(re.escape(ch) if not in_bracket else ch)
            i += 1
    return "".join(out)


class _SuiteVM:
    def __init__(self, root_dir: Path):
        self.root_dir = root_dir.resolve()
        self.loaded: dict[Path, object] = {}
        self.loading: set[Path] = set()
        self.loaded_files: list[Path] = []
        self.steps = 0
        self.max_steps = 2_000_000

    def _make_globals(self, cur_file: Path) -> _Env:
        def _require(target):
            s = str(target).replace("\\", "/")
            if s.startswith("./"):
                s = s[2:]
            base = cur_file.parent / s
            if base.is_dir() and (base / "init.luau").exists():
                cand = (base / "init.luau").resolve()
            elif base.suffix == ".luau":
                cand = base.resolve()
            else:
                cand = base.with_suffix(".luau").resolve()
                if not cand.exists() and (base / "init.luau").exists():
                    cand = (base / "init.luau").resolve()
            if not cand.is_relative_to(self.root_dir):
                raise _LuauError(f"require escapes suite root: {target}")
            if not cand.exists():
                raise _LuauError(f"require target not found: {cand}")
            return self.run_file(cand)

        math_t = _LuauTable({
            "pi": math.pi, "huge": float("inf"),
            "abs": abs, "floor": math.floor, "ceil": math.ceil, "sqrt": math.sqrt,
            "sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin,
            "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
            "rad": math.radians, "deg": math.degrees, "exp": math.exp, "log": math.log,
            "min": lambda *a: min(a), "max": lambda *a: max(a),
            "clamp": lambda x, lo, hi: max(lo, min(hi, x)),
            "sign": lambda x: -1 if x < 0 else (1 if x > 0 else 0),
            "pow": pow, "fmod": math.fmod,
            "round": lambda x: int(math.floor(x + 0.5)) if x >= 0 else int(math.ceil(x - 0.5)),
        })

        def _t_insert(t, a, b=_UNSET):
            if b is _UNSET:
                t[t.length() + 1] = a
            else:
                pos = int(a)
                ln = t.length()
                for i in range(ln, pos - 1, -1):
                    t[i + 1] = t.raw_get(i)
                t[pos] = b

        def _t_remove(t, pos=_UNSET):
            ln = t.length()
            if ln == 0:
                return None
            idx = ln if pos is _UNSET or pos is None else int(pos)
            if idx < 1 or idx > ln:
                return None
            val = t.raw_get(idx)
            for i in range(idx, ln):
                t[i] = t.raw_get(i + 1)
            t.pop(ln, None)
            return val

        def _t_sort(t, comp=None):
            ln = t.length()
            items = [t.raw_get(i) for i in range(1, ln + 1)]
            if comp is not None:
                def _cmp(a, b):
                    if comp(a, b):
                        return -1
                    if comp(b, a):
                        return 1
                    return 0
                items.sort(key=functools.cmp_to_key(_cmp))
            else:
                items.sort()
            for i, v in enumerate(items, 1):
                t[i] = v

        def _t_unpack(t, i=1, j=_UNSET):
            start = int(i)
            end = t.length() if j is _UNSET or j is None else int(j)
            return tuple(t.raw_get(k) for k in range(start, end + 1))

        def _t_clear(t):
            t.clear()

        def _t_find(t, value, init=1):
            ln = t.length()
            for i in range(int(init), ln + 1):
                if t.raw_get(i) == value:
                    return i
            return None

        def _t_clone(t):
            nt = _LuauTable(list(t.items()))
            nt._mt = t._mt
            return nt

        table_t = _LuauTable({
            "insert": _t_insert,
            "remove": _t_remove,
            "sort": _t_sort,
            "concat": lambda t, sep="", i=1, j=None: str(sep).join(
                str(t.raw_get(k, "")) for k in range(int(i), (t.length() if j is None else int(j)) + 1)
            ),
            "clone": _t_clone,
            "unpack": _t_unpack,
            "clear": _t_clear,
            "find": _t_find,
        })

        def _s_sub(s, i, j=None):
            st = str(s)
            n = len(st)
            ii = int(i)
            if ii < 0:
                ii = n + ii + 1
            start = max(0, ii - 1)
            if j is None:
                end = n
            else:
                jj = int(j)
                end = n + jj + 1 if jj < 0 else jj
            return st[start:max(0, end)]

        def _s_find(s, pat, init=1, plain=False):
            st = str(s)
            st_pos = max(0, int(init) - 1 if int(init) >= 1 else len(st) + int(init))
            if plain:
                idx = st.find(str(pat), st_pos)
                if idx == -1:
                    return None
                return (idx + 1, idx + len(str(pat)))
            rx = re.compile(_lua_pat_to_re(str(pat)))
            m = rx.search(st, st_pos)
            if not m:
                return None
            caps = m.groups()
            return (m.start() + 1, m.end(), *caps) if caps else (m.start() + 1, m.end())

        def _s_match(s, pat, init=1):
            st = str(s)
            st_pos = max(0, int(init) - 1 if int(init) >= 1 else len(st) + int(init))
            rx = re.compile(_lua_pat_to_re(str(pat)))
            m = rx.search(st, st_pos)
            if not m:
                return None
            caps = m.groups()
            if caps:
                return caps[0] if len(caps) == 1 else tuple(caps)
            return m.group(0)

        def _s_gsub(s, pat, repl, n=None):
            st = str(s)
            rx = re.compile(_lua_pat_to_re(str(pat)))
            count = 0 if n is None else max(0, int(n))
            if callable(repl):
                def _fn(m):
                    g = m.groups()
                    res = repl(*(g if g else (m.group(0),)))
                    return m.group(0) if res is None else str(res)
                return rx.subn(_fn, st, count=count)
            if isinstance(repl, _LuauTable):
                def _fn(m):
                    key = m.group(1) if m.groups() else m.group(0)
                    res = repl.get_with_mt(key)
                    return m.group(0) if res is None else str(res)
                return rx.subn(_fn, st, count=count)
            rstr = str(repl)
            def _fn(m):
                def _cap(cm):
                    idx = int(cm.group(1))
                    if idx == 0:
                        return m.group(0)
                    return m.group(idx) if idx <= len(m.groups()) and m.group(idx) is not None else ""
                return re.sub(r"%([0-9])", _cap, rstr).replace("%%", "%")
            return rx.subn(_fn, st, count=count)

        def _s_rep(s, n, sep=""):
            cnt = int(n)
            if cnt <= 0:
                return ""
            return str(sep).join([str(s)] * cnt)

        def _lua_quote(val) -> str:
            if val is None:
                return "nil"
            if val is True:
                return "true"
            if val is False:
                return "false"
            if isinstance(val, (int, float)):
                return repr(val)
            s = str(val)
            out = ['"']
            for ch in s:
                if ch == "\\":
                    out.append("\\\\")
                elif ch == '"':
                    out.append('\\"')
                elif ch == "\n":
                    out.append("\\\n")
                elif ch == "\r":
                    out.append("\\r")
                elif ch == "\0":
                    out.append("\\0")
                else:
                    out.append(ch)
            out.append('"')
            return "".join(out)

        def _fmt_arg(spec: str, val):
            if spec == "s":
                if val is None:
                    return "nil"
                if val is True:
                    return "true"
                if val is False:
                    return "false"
            return val

        def _s_format(fmt, *a):
            fstr = str(fmt)
            if "%q" not in fstr:
                specs = [m.group(2) for m in re.finditer(r"%%|%([\-+0 #]*\d*(?:\.\d+)?)([a-zA-Z])", fstr) if m.group(2)]
                conv = tuple(
                    _fmt_arg(specs[idx], v) if idx < len(specs) else v
                    for idx, v in enumerate(a)
                )
                return fstr % conv
            parts = []
            ai = 0
            i = 0
            n = len(fstr)
            while i < n:
                if fstr[i] == "%" and i + 1 < n:
                    if fstr[i + 1] == "%":
                        parts.append("%")
                        i += 2
                        continue
                    m = re.match(r"%([\-+0 #]*\d*(?:\.\d+)?)([a-zA-Z])", fstr[i:])
                    if m:
                        spec = m.group(2)
                        val = a[ai] if ai < len(a) else None
                        ai += 1
                        if spec == "q":
                            parts.append(_lua_quote(val))
                        else:
                            parts.append(m.group(0) % (_fmt_arg(spec, val),))
                        i += len(m.group(0))
                        continue
                parts.append(fstr[i])
                i += 1
            return "".join(parts)

        string_t = _LuauTable({
            "format": _s_format,
            "lower": lambda s: str(s).lower(),
            "upper": lambda s: str(s).upper(),
            "len": lambda s: len(str(s)),
            "rep": _s_rep,
            "sub": _s_sub,
            "find": _s_find,
            "match": _s_match,
            "gsub": _s_gsub,
        })
        self._string_lib = string_t

        vec3_t = _LuauTable({
            "new": lambda x=0, y=0, z=0: _Vec3(x, y, z),
            "zero": _Vec3(0, 0, 0),
            "one": _Vec3(1, 1, 1),
            "xAxis": _Vec3(1, 0, 0),
            "yAxis": _Vec3(0, 1, 0),
            "zAxis": _Vec3(0, 0, 1),
        })
        cf_t = _LuauTable({
            "new": _CFrame.new,
            "Angles": lambda rx=0, ry=0, rz=0: _CFrame.from_angles(rx, ry, rz),
            "FromEulerAnglesXYZ": lambda rx=0, ry=0, rz=0: _CFrame.from_angles(rx, ry, rz),
            "identity": _CFrame(),
        })

        def _ipairs(t):
            return [(i, t.raw_get(i)) for i in range(1, t.length() + 1)]

        def _pairs(t):
            return list(t.items())

        def _setmetatable(t, mt):
            if isinstance(t, _LuauTable):
                t._mt = mt
            return t

        def _getmetatable(t):
            return t._mt if isinstance(t, _LuauTable) else None

        def _rawget(t, k):
            return t.raw_get(k) if isinstance(t, _LuauTable) else None

        def _rawset(t, k, v):
            if isinstance(t, _LuauTable):
                t[k] = v
            return t

        def _tonumber(x, base=None):
            if isinstance(x, (int, float)) and not isinstance(x, bool) and base is None:
                return x
            s = str(x).strip()
            try:
                if base is not None:
                    return int(s, int(base))
                if s.lower().startswith("0x"):
                    return int(s, 16)
                if "." in s or "e" in s.lower():
                    return float(s)
                return int(s)
            except Exception:
                return None

        def _tostring(x):
            if x is None: return "nil"
            if x is True: return "true"
            if x is False: return "false"
            return str(x)

        def _lua_type(x):
            if x is None: return "nil"
            if isinstance(x, bool): return "boolean"
            if isinstance(x, (int, float)): return "number"
            if isinstance(x, str): return "string"
            if isinstance(x, _LuauTable): return "table"
            if callable(x): return "function"
            return "userdata"

        def _error(msg="error", _level=1):
            raise _LuauError(msg)

        def _assert(cond, *rest):
            if not self._truthy(cond):
                msg = rest[0] if rest else "assertion failed!"
                raise _LuauError(msg)
            return (cond, *rest) if rest else cond

        def _pcall(fn, *args):
            try:
                res = fn(*args)
                if isinstance(res, tuple):
                    return (True, *res)
                return (True, res)
            except (_ReturnSig, _BreakSig, _ContinueSig):
                raise
            except _LuauError as le:
                return (False, le.value)
            except Exception as exc:
                return (False, str(exc))

        def _xpcall(fn, handler, *args):
            try:
                res = fn(*args)
                if isinstance(res, tuple):
                    return (True, *res)
                return (True, res)
            except (_ReturnSig, _BreakSig, _ContinueSig):
                raise
            except _LuauError as le:
                hres = handler(le.value) if callable(handler) else le.value
                return (False, hres)
            except Exception as exc:
                hres = handler(str(exc)) if callable(handler) else str(exc)
                return (False, hres)

        return _Env(None, {
            "require": _require, "math": math_t, "table": table_t, "string": string_t,
            "Vector3": vec3_t, "CFrame": cf_t, "ipairs": _ipairs, "pairs": _pairs,
            "setmetatable": _setmetatable, "getmetatable": _getmetatable,
            "rawget": _rawget, "rawset": _rawset,
            "tonumber": _tonumber, "tostring": _tostring, "type": _lua_type,
            "unpack": _t_unpack,
            "error": _error, "assert": _assert, "pcall": _pcall, "xpcall": _xpcall,
            "select": lambda idx, *a: len(a) if idx == "#" else a[int(idx) - 1:],
        })

    def run_file(self, path: Path):
        path = path.resolve()
        if path in self.loaded:
            return self.loaded[path]
        if path in self.loading:
            raise _LuauError(f"Cyclic require: {path.name}")
        self.loading.add(path)
        src = path.read_text(encoding="utf-8")
        ast_block = _Parser(_tokenize(src)).parse_block()
        env = self._make_globals(path)
        res = None
        try:
            self._exec_block(ast_block, env)
        except _ReturnSig as rs:
            res = rs.vals[0] if rs.vals else None
        self.loading.remove(path)
        self.loaded[path] = res
        self.loaded_files.append(path)
        return res

    def _truthy(self, v):
        return v is not None and v is not False

    @staticmethod
    def _lua_str(v) -> str:
        if v is None:
            return "nil"
        if v is True:
            return "true"
        if v is False:
            return "false"
        return str(v)

    @staticmethod
    def _first(v):
        if isinstance(v, tuple):
            return v[0] if v else None
        return v

    def _exec_block(self, stmts, env: _Env):
        for st in stmts:
            self.steps += 1
            if self.steps > self.max_steps:
                raise _LuauError("Luau step budget exceeded")
            tag = st[0]
            if tag == "local":
                _, names, exprs = st
                vals = self._eval_list(exprs, env)
                for i, nm in enumerate(names):
                    env.vars[nm] = vals[i] if i < len(vals) else None
            elif tag == "local_func":
                _, name, params, body = st
                env.vars[name] = None
                env.vars[name] = self._make_fn(params, body, env)
            elif tag == "func_def":
                _, parts, params, body = st
                fn = self._make_fn(params, body, env)
                if len(parts) == 1:
                    env.set_existing(parts[0], fn)
                else:
                    obj = env.get(parts[0])
                    for p in parts[1:-1]:
                        obj = obj.get_with_mt(p) if isinstance(obj, _LuauTable) else obj[p]
                    obj[parts[-1]] = fn
            elif tag == "assign":
                _, lhs, rhs = st
                vals = self._eval_list(rhs, env)
                for i, target in enumerate(lhs):
                    val = vals[i] if i < len(vals) else None
                    self._assign_target(target, val, env)
            elif tag == "aug_assign":
                _, target, op, rhs = st
                tt = target[0]
                if tt == "var":
                    cur = env.get(target[1])
                    def _setter(nv, _nm=target[1]):
                        env.set_existing(_nm, nv)
                elif tt == "attr":
                    obj = self._first(self._eval(target[1], env))
                    attr_name = target[2]
                    if isinstance(obj, _LuauTable):
                        cur = obj.get_with_mt(attr_name)
                    elif isinstance(obj, str):
                        cur = self._string_lib.raw_get(attr_name)
                    else:
                        cur = getattr(obj, attr_name)
                    def _setter(nv, _obj=obj, _k=attr_name):
                        _obj[_k] = nv
                elif tt == "index":
                    obj = self._first(self._eval(target[1], env))
                    key = self._first(self._eval(target[2], env))
                    cur = obj.get_with_mt(key) if isinstance(obj, _LuauTable) else obj.get(key)
                    def _setter(nv, _obj=obj, _k=key):
                        _obj[_k] = nv
                else:
                    raise _LuauError(f"Invalid aug_assign target {tt}")
                rv = self._first(self._eval(rhs, env))
                if op == "+": nv = cur + rv
                elif op == "-": nv = cur - rv
                elif op == "*": nv = cur * rv
                elif op == "/": nv = cur / rv
                elif op == "//": nv = math.floor(cur / rv)
                elif op == "%": nv = cur - math.floor(cur / rv) * rv
                elif op == "^": nv = cur ** rv
                elif op == "..": nv = f"{self._lua_str(cur)}{self._lua_str(rv)}"
                else: raise _LuauError(f"Unknown compound operator {op}=")
                _setter(nv)
            elif tag == "return":
                raise _ReturnSig(self._eval_list(st[1], env))
            elif tag == "if":
                _, branches, else_b = st
                done = False
                for cond, blk in branches:
                    if self._truthy(self._first(self._eval(cond, env))):
                        self._exec_block(blk, _Env(env))
                        done = True
                        break
                if not done and else_b:
                    self._exec_block(else_b, _Env(env))
            elif tag == "for_num":
                _, nm, s_e, e_e, st_e, body = st
                sv = self._first(self._eval(s_e, env))
                ev = self._first(self._eval(e_e, env))
                stv = self._first(self._eval(st_e, env))
                cur = sv
                try:
                    while (cur <= ev if stv > 0 else cur >= ev):
                        le = _Env(env, {nm: cur})
                        try:
                            self._exec_block(body, le)
                        except _ContinueSig:
                            pass
                        cur += stv
                except _BreakSig:
                    pass
            elif tag == "for_in":
                _, names, it_exprs, body = st
                it_vals = self._eval_list(it_exprs, env)
                it_fn = it_vals[0] if len(it_vals) > 0 else None
                state = it_vals[1] if len(it_vals) > 1 else None
                ctrl = it_vals[2] if len(it_vals) > 2 else None
                try:
                    if callable(it_fn):
                        while True:
                            self.steps += 1
                            if self.steps > self.max_steps:
                                raise _LuauError("Luau step budget exceeded")
                            res = it_fn(state, ctrl)
                            res_t = res if isinstance(res, tuple) else (res,)
                            if not res_t or res_t[0] is None:
                                break
                            ctrl = res_t[0]
                            le = _Env(env, {nm: (res_t[i] if i < len(res_t) else None) for i, nm in enumerate(names)})
                            try:
                                self._exec_block(body, le)
                            except _ContinueSig:
                                pass
                    else:
                        for item in it_fn:
                            vals = item if isinstance(item, tuple) else (item,)
                            le = _Env(env, {nm: (vals[i] if i < len(vals) else None) for i, nm in enumerate(names)})
                            try:
                                self._exec_block(body, le)
                            except _ContinueSig:
                                pass
                except _BreakSig:
                    pass
            elif tag == "while":
                _, cond, body = st
                try:
                    while self._truthy(self._first(self._eval(cond, env))):
                        try:
                            self._exec_block(body, _Env(env))
                        except _ContinueSig:
                            pass
                except _BreakSig:
                    pass
            elif tag == "repeat":
                _, body, cond = st
                try:
                    while True:
                        le = _Env(env)
                        try:
                            self._exec_block(body, le)
                        except _ContinueSig:
                            pass
                        if self._truthy(self._first(self._eval(cond, le))):
                            break
                except _BreakSig:
                    pass
            elif tag == "break":
                raise _BreakSig()
            elif tag == "continue":
                raise _ContinueSig()
            elif tag == "do":
                self._exec_block(st[1], _Env(env))
            elif tag == "expr_stmt":
                self._eval(st[1], env)

    def _assign_target(self, target, val, env):
        t = target[0]
        if t == "var":
            env.set_existing(target[1], val)
        elif t == "attr":
            self._eval(target[1], env)[target[2]] = val
        elif t == "index":
            self._eval(target[1], env)[self._eval(target[2], env)] = val

    def _make_fn(self, params, body, closure_env):
        def _fn(*args):
            fe = _Env(closure_env)
            va = []
            for i, p in enumerate(params):
                if p == "...":
                    va = list(args[i:])
                    break
                fe.vars[p] = args[i] if i < len(args) else None
            fe.vars["..."] = va
            try:
                self._exec_block(body, fe)
            except _ReturnSig as rs:
                if not rs.vals:
                    return None
                return rs.vals[0] if len(rs.vals) == 1 else tuple(rs.vals)
            return None
        return _fn

    def _eval_list(self, exprs, env):
        out = []
        for idx, e in enumerate(exprs):
            if e[0] == "varargs":
                va = env.get("...") or []
                out.extend(va if idx == len(exprs) - 1 else ([va[0]] if va else [None]))
            else:
                v = self._eval(e, env)
                if idx == len(exprs) - 1 and isinstance(v, tuple):
                    out.extend(v)
                else:
                    out.append(v[0] if isinstance(v, tuple) else v)
        return out

    def _eval(self, node, env):
        tag = node[0]
        if tag in ("num", "str", "lit"):
            return node[1]
        if tag == "var":
            return env.get(node[1])
        if tag == "varargs":
            va = env.get("...") or []
            return va[0] if va else None
        if tag == "func":
            return self._make_fn(node[1], node[2], env)
        if tag == "paren":
            return self._first(self._eval(node[1], env))
        if tag == "if_expr":
            _, c, t, elifs, e = node
            if self._truthy(self._first(self._eval(c, env))):
                return self._eval(t, env)
            for ec, et in elifs:
                if self._truthy(self._first(self._eval(ec, env))):
                    return self._eval(et, env)
            return self._eval(e, env)
        if tag == "table":
            tb = _LuauTable()
            ai = 1
            fields = node[1]
            for idx_f, f in enumerate(fields):
                if f[0] == "arr":
                    v = self._eval(f[1], env)
                    if idx_f == len(fields) - 1 and isinstance(v, tuple):
                        for ev in v:
                            tb[ai] = ev
                            ai += 1
                    else:
                        tb[ai] = self._first(v)
                        ai += 1
                else:
                    tb[self._first(self._eval(f[1], env))] = self._first(self._eval(f[2], env))
            return tb
        if tag == "attr":
            obj = self._first(self._eval(node[1], env))
            if isinstance(obj, _LuauTable):
                return obj.get_with_mt(node[2])
            if isinstance(obj, str):
                return self._string_lib.raw_get(node[2])
            return getattr(obj, node[2])
        if tag == "index":
            obj = self._first(self._eval(node[1], env))
            key = self._first(self._eval(node[2], env))
            if isinstance(obj, _LuauTable):
                return obj.get_with_mt(key)
            return obj.get(key)
        if tag == "call":
            fn = self._first(self._eval(node[1], env))
            args = self._eval_list(node[2], env)
            if fn is None:
                raise _LuauError(f"attempt to call a nil value ({node[1]})")
            return fn(*args)
        if tag == "mcall":
            obj = self._first(self._eval(node[1], env))
            args = self._eval_list(node[3], env)
            if isinstance(obj, _LuauTable):
                fn = obj.get_with_mt(node[2])
                if fn is None:
                    raise _LuauError(f"attempt to call nil method '{node[2]}'")
                return fn(obj, *args)
            if isinstance(obj, str):
                fn = self._string_lib.raw_get(node[2])
                if fn is None:
                    raise _LuauError(f"unknown string method '{node[2]}'")
                return fn(obj, *args)
            return getattr(obj, node[2])(*args)
        if tag == "unop":
            op, v = node[1], self._first(self._eval(node[2], env))
            if op == "-": return -v
            if op == "not": return not self._truthy(v)
            if op == "#": return v.length() if isinstance(v, _LuauTable) else len(v)
        if tag == "binop":
            op = node[1]
            if op == "and":
                lv = self._first(self._eval(node[2], env))
                return self._first(self._eval(node[3], env)) if self._truthy(lv) else lv
            if op == "or":
                lv = self._first(self._eval(node[2], env))
                return lv if self._truthy(lv) else self._first(self._eval(node[3], env))
            l, r = self._first(self._eval(node[2], env)), self._first(self._eval(node[3], env))
            if op == "+": return l + r
            if op == "-": return l - r
            if op == "*": return l * r
            if op == "/": return l / r
            if op == "//": return math.floor(l / r)
            if op == "%": return l - math.floor(l / r) * r
            if op == "^": return l ** r
            if op == "..": return f"{self._lua_str(l)}{self._lua_str(r)}"
            if op == "==": return (type(l) is bool) == (type(r) is bool) and l == r
            if op == "~=": return not ((type(l) is bool) == (type(r) is bool) and l == r)
            if op == "<": return l < r
            if op == ">": return l > r
            if op == "<=": return l <= r
            if op == ">=": return l >= r
        raise _LuauError(f"Unknown AST node {tag}")


# --- 3D Geometry, Z-Fight, Grounding & Voxel-IoU Auditing ---
def _rot_mat_deg(r_deg):
    rx, ry, rz = [math.radians(float(v)) for v in r_deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = ((1, 0, 0), (0, cx, -sx), (0, sx, cx))
    Ry = ((cy, 0, sy), (0, 1, 0), (-sy, 0, cy))
    Rz = ((cz, -sz, 0), (sz, cz, 0), (0, 0, 1))
    def mm(a, b):
        return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))
    return mm(mm(Rx, Ry), Rz)


def _part_aabb(pt: dict) -> tuple[float, float, float, float, float, float]:
    px, py, pz = [float(v) for v in pt["p"]]
    sx, sy, sz = [float(v) for v in pt["sz"]]
    r = pt.get("r")
    if not r or all(abs(float(v)) < 1e-6 for v in r):
        return (px - 0.5 * sx, py - 0.5 * sy, pz - 0.5 * sz, px + 0.5 * sx, py + 0.5 * sy, pz + 0.5 * sz)
    rm = _rot_mat_deg(r)
    hx = 0.5 * (abs(rm[0][0]) * sx + abs(rm[0][1]) * sy + abs(rm[0][2]) * sz)
    hy = 0.5 * (abs(rm[1][0]) * sx + abs(rm[1][1]) * sy + abs(rm[1][2]) * sz)
    hz = 0.5 * (abs(rm[2][0]) * sx + abs(rm[2][1]) * sy + abs(rm[2][2]) * sz)
    return (px - hx, py - hy, pz - hz, px + hx, py + hy, pz + hz)


def _block_faces(pt: dict):
    """6 oriented quads (normal, d, 4 verts) for a Block part."""
    px, py, pz = [float(v) for v in pt["p"]]
    hx, hy, hz = [0.5 * float(v) for v in pt["sz"]]
    r = pt.get("r")
    rm = _rot_mat_deg(r) if (r and any(abs(float(v)) >= 1e-6 for v in r)) else ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    def tf(lx, ly, lz):
        return (
            rm[0][0] * lx + rm[0][1] * ly + rm[0][2] * lz + px,
            rm[1][0] * lx + rm[1][1] * ly + rm[1][2] * lz + py,
            rm[2][0] * lx + rm[2][1] * ly + rm[2][2] * lz + pz,
        )
    def tn(lx, ly, lz):
        return (
            rm[0][0] * lx + rm[0][1] * ly + rm[0][2] * lz,
            rm[1][0] * lx + rm[1][1] * ly + rm[1][2] * lz,
            rm[2][0] * lx + rm[2][1] * ly + rm[2][2] * lz,
        )
    spec = [
        ((1, 0, 0), ((hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz))),
        ((-1, 0, 0), ((-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz))),
        ((0, 1, 0), ((-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz))),
        ((0, -1, 0), ((-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz))),
        ((0, 0, 1), ((-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz))),
        ((0, 0, -1), ((-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz))),
    ]
    out = []
    for n, vs in spec:
        wn = tn(*n)
        wvs = [tf(*v) for v in vs]
        d = wn[0] * wvs[0][0] + wn[1] * wvs[0][1] + wn[2] * wvs[0][2]
        out.append((wn, d, wvs))
    return out


def _poly2d_clip_area(poly, clip) -> float:
    def area(p):
        return abs(sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p)))) * 0.5
    def orient(p):
        if sum((p[(i + 1) % len(p)][0] - p[i][0]) * (p[(i + 1) % len(p)][1] + p[i][1]) for i in range(len(p))) > 0:
            return list(reversed(p))
        return list(p)
    poly, clip = orient(poly), orient(clip)
    for i in range(len(clip)):
        ax, ay = clip[i]
        bx, by = clip[(i + 1) % len(clip)]
        ex, ey = bx - ax, by - ay
        inp = poly
        poly = []
        if not inp:
            return 0.0
        s = inp[-1]
        for e in inp:
            e_in = ex * (e[1] - ay) - ey * (e[0] - ax) >= -1e-9
            s_in = ex * (s[1] - ay) - ey * (s[0] - ax) >= -1e-9
            if e_in:
                if not s_in:
                    dx, dy = e[0] - s[0], e[1] - s[1]
                    den = ex * dy - ey * dx
                    if abs(den) > 1e-12:
                        t = (ex * (ay - s[1]) - ey * (ax - s[0])) / den
                        poly.append((s[0] + t * dx, s[1] + t * dy))
                poly.append(e)
            elif s_in:
                dx, dy = e[0] - s[0], e[1] - s[1]
                den = ex * dy - ey * dx
                if abs(den) > 1e-12:
                    t = (ex * (ay - s[1]) - ey * (ax - s[0])) / den
                    poly.append((s[0] + t * dx, s[1] + t * dy))
            s = e
    return area(poly) if len(poly) >= 3 else 0.0


def _is_rotated(pt: dict, eps: float = 1e-4) -> bool:
    r = pt.get("r")
    return bool(r) and any(abs(float(v)) >= eps for v in r)


def _part_obb(pt: dict):
    """Returns (center_3, axes_3x3_cols, half_extents_3)."""
    px, py, pz = [float(v) for v in pt["p"]]
    hx, hy, hz = [0.5 * float(v) for v in pt["sz"]]
    if not _is_rotated(pt):
        return (px, py, pz), ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), (hx, hy, hz)
    rm = _rot_mat_deg(pt["r"])
    axes = (
        (rm[0][0], rm[1][0], rm[2][0]),
        (rm[0][1], rm[1][1], rm[2][1]),
        (rm[0][2], rm[1][2], rm[2][2]),
    )
    return (px, py, pz), axes, (hx, hy, hz)


def _obb_overlap(o1, o2, min_depth: float = 0.0, strict: bool = True) -> bool:
    """3D Separating Axis Theorem (15 axes) for two OBBs.
    Returns True iff penetration along all valid axes exceeds `min_depth` (or >= if strict=False).
    """
    c1, u, h1 = o1
    c2, v, h2 = o2
    tx, ty, tz = c2[0] - c1[0], c2[1] - c1[1], c2[2] - c1[2]
    # Test 3 face normals of o1, 3 of o2, and 9 cross products
    for i in range(3):
        lx, ly, lz = u[i]
        dist = abs(tx * lx + ty * ly + tz * lz)
        r1 = h1[i]
        r2 = (
            h2[0] * abs(v[0][0] * lx + v[0][1] * ly + v[0][2] * lz)
            + h2[1] * abs(v[1][0] * lx + v[1][1] * ly + v[1][2] * lz)
            + h2[2] * abs(v[2][0] * lx + v[2][1] * ly + v[2][2] * lz)
        )
        pen = r1 + r2 - dist
        if (pen <= min_depth) if strict else (pen < min_depth):
            return False
    for j in range(3):
        lx, ly, lz = v[j]
        dist = abs(tx * lx + ty * ly + tz * lz)
        r2 = h2[j]
        r1 = (
            h1[0] * abs(u[0][0] * lx + u[0][1] * ly + u[0][2] * lz)
            + h1[1] * abs(u[1][0] * lx + u[1][1] * ly + u[1][2] * lz)
            + h1[2] * abs(u[2][0] * lx + u[2][1] * ly + u[2][2] * lz)
        )
        pen = r1 + r2 - dist
        if (pen <= min_depth) if strict else (pen < min_depth):
            return False
    for i in range(3):
        ui = u[i]
        for j in range(3):
            vj = v[j]
            lx = ui[1] * vj[2] - ui[2] * vj[1]
            ly = ui[2] * vj[0] - ui[0] * vj[2]
            lz = ui[0] * vj[1] - ui[1] * vj[0]
            l2 = lx * lx + ly * ly + lz * lz
            if l2 < 1e-10:
                continue
            inv_l = 1.0 / math.sqrt(l2)
            lx *= inv_l
            ly *= inv_l
            lz *= inv_l
            dist = abs(tx * lx + ty * ly + tz * lz)
            r1 = (
                h1[0] * abs(u[0][0] * lx + u[0][1] * ly + u[0][2] * lz)
                + h1[1] * abs(u[1][0] * lx + u[1][1] * ly + u[1][2] * lz)
                + h1[2] * abs(u[2][0] * lx + u[2][1] * ly + u[2][2] * lz)
            )
            r2 = (
                h2[0] * abs(v[0][0] * lx + v[0][1] * ly + v[0][2] * lz)
                + h2[1] * abs(v[1][0] * lx + v[1][1] * ly + v[1][2] * lz)
                + h2[2] * abs(v[2][0] * lx + v[2][1] * ly + v[2][2] * lz)
            )
            pen = r1 + r2 - dist
            if (pen <= min_depth) if strict else (pen < min_depth):
                return False
    return True


def _is_substantive_part(pt: dict) -> bool:
    sx, sy, sz = [float(v) for v in pt["sz"]]
    vol = sx * sy * sz
    return vol >= MIN_SUBSTANTIVE_VOL and max(sx, sy, sz) >= MIN_SUBSTANTIVE_MAX_DIM


def _is_collidable_solid(pt: dict) -> bool:
    return pt.get("c") is not False and pt.get("m") not in NON_COLLIDABLE_MATS and pt.get("m") != "anchor"


def _is_tiny_non_collidable(pt: dict) -> bool:
    if _is_collidable_solid(pt):
        return False
    sx, sy, sz = [float(v) for v in pt["sz"]]
    return max(sx, sy, sz) <= TINY_NC_MAX_DIM or (sx * sy * sz) < TINY_NC_MAX_VOL


def _part_dedup_key(pt: dict) -> tuple:
    # Coarse spatial quantization collapses exact-pose and sub-0.25-stud jittered stacking spam;
    # tiny (max_dim <= 1.0 stud or vol < 0.25) non-collidable decor uses a coarser 1.5-stud bucket to block clump spam.
    # Non-collidable parts omit rotation (rx, ry, rz) so rotating copies in place collapse to 1 part.
    sx_f, sy_f, sz_f = [float(v) for v in pt["sz"]]
    is_coll = _is_collidable_solid(pt)
    if _is_tiny_non_collidable(pt):
        g = TINY_NC_DEDUP_GRID
        px, py, pz = [round(float(v) / g) * g for v in pt["p"]]
    else:
        px, py, pz = [round(float(v) * 2.0) / 2.0 for v in pt["p"]]
    sx, sy, sz = round(sx_f, 1), round(sy_f, 1), round(sz_f, 1)
    if not is_coll:
        return (pt.get("s", "Block"), pt.get("m"), px, py, pz, sx, sy, sz)
    r = pt.get("r") or [0.0, 0.0, 0.0]
    rx, ry, rz = [round(float(v) / 5.0) * 5.0 for v in r]
    return (pt.get("s", "Block"), pt.get("m"), px, py, pz, sx, sy, sz, rx, ry, rz)


def _count_dedup_substantive(parts: list[dict]) -> int:
    seen_collidable: set[tuple] = set()
    seen_nc_regular: set[tuple] = set()
    seen_tiny_nc: set[tuple] = set()
    for p in parts:
        if p.get("m") != "anchor" and _is_substantive_part(p):
            pk = _part_dedup_key(p)
            if _is_collidable_solid(p):
                seen_collidable.add(pk)
            elif _is_tiny_non_collidable(p):
                seen_tiny_nc.add(pk)
            else:
                seen_nc_regular.add(pk)
    nc_counted = min(len(seen_nc_regular) + min(len(seen_tiny_nc), MAX_TINY_NC_SUBSTANTIVE), MAX_NC_SUBSTANTIVE_PER_BUILD)
    return len(seen_collidable) + nc_counted


def _count_dedup_emissive(parts: list[dict]) -> int:
    seen: set[tuple] = set()
    for p in parts:
        if p.get("m") in ("lantern", "accent") and _is_substantive_part(p):
            seen.add(_part_dedup_key(p))
    return len(seen)


def _sphere_obb_overlap(c_ball, r_ball: float, obb, min_depth: float = 0.08) -> bool:
    """Exact sphere-vs-OBB interior overlap test (penetration > min_depth)."""
    c_box, axes, half = obb
    dx, dy, dz = c_ball[0] - c_box[0], c_ball[1] - c_box[1], c_ball[2] - c_box[2]
    dist2 = 0.0
    inside = True
    for i in range(3):
        ax = axes[i]
        proj = dx * ax[0] + dy * ax[1] + dz * ax[2]
        hi = half[i]
        if proj > hi:
            inside = False
            d = proj - hi
            dist2 += d * d
        elif proj < -hi:
            inside = False
            d = -hi - proj
            dist2 += d * d
    if inside:
        return r_ball > min_depth
    return (r_ball - math.sqrt(dist2)) > min_depth


def _same_pose_overlap(pi: dict, pj: dict) -> bool:
    """True when two curved parts (Cyl/Ball) are stacked at nearly identical pose/size."""
    px1, py1, pz1 = [float(v) for v in pi["p"]]
    px2, py2, pz2 = [float(v) for v in pj["p"]]
    d = math.sqrt((px1 - px2) ** 2 + (py1 - py2) ** 2 + (pz1 - pz2) ** 2)
    if d > 0.05:
        return False
    sx1, sy1, sz1 = [float(v) for v in pi["sz"]]
    sx2, sy2, sz2 = [float(v) for v in pj["sz"]]
    if max(abs(sx1 - sx2), abs(sy1 - sy2), abs(sz1 - sz2)) > 0.05:
        return False
    return True


def _count_zfight_and_overlap(parts: list[dict]) -> tuple[int, int]:
    """Returns (zfight_pairs, solid_3d_overlap_pairs) across Block, Cyl, Ball, Wedge."""
    aabbs = [_part_aabb(pt) for pt in parts]
    shapes = [pt.get("s", "Block") for pt in parts]
    obbs = [_part_obb(pt) for pt in parts]
    rotated = [_is_rotated(pt) for pt in parts]
    coll = [
        (pt.get("c") is not False and pt.get("m") not in NON_COLLIDABLE_MATS and pt.get("m") != "anchor")
        for pt in parts
    ]
    n = len(parts)

    # 1. Solid 3D interior overlap (>0.08 studs) for ALL collidable non-anchor shapes
    ov = 0
    for i in range(n):
        if not coll[i]:
            continue
        pi = parts[i]
        si = shapes[i]
        a = aabbs[i]
        for j in range(i + 1, n):
            if not coll[j]:
                continue
            pj = parts[j]
            sj = shapes[j]
            b = aabbs[j]
            # Fast AABB broad-phase
            if not (min(a[3], b[3]) - max(a[0], b[0]) > 0.08 and
                    min(a[4], b[4]) - max(a[1], b[1]) > 0.08 and
                    min(a[5], b[5]) - max(a[2], b[2]) > 0.08):
                continue
            if si == "Ball" and sj == "Ball":
                ci, cj = obbs[i][0], obbs[j][0]
                d = math.sqrt((ci[0] - cj[0]) ** 2 + (ci[1] - cj[1]) ** 2 + (ci[2] - cj[2]) ** 2)
