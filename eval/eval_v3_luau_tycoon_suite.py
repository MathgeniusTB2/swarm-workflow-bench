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
