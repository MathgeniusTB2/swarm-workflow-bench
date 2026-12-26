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
