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


# --- Reuse core pure-Python Luau VM extended with require("./..."), Vector3, CFrame ---
class _LuauTable(dict):
    def __init__(self, items=None):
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

    def __truediv__(self, s):
        s = float(s)
        return _Vec3(self.X / s, self.Y / s, self.Z / s)


class _CFrame:
    __slots__ = ("pos", "r")  # r = 3x3 row-major

    def __init__(self, pos=(0.0, 0.0, 0.0), r=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))):
        self.pos = (float(pos[0]), float(pos[1]), float(pos[2]))
        self.r = r

    @property
    def Position(self):
        return _Vec3(*self.pos)

    @property
    def X(self): return self.pos[0]
    @property
    def Y(self): return self.pos[1]
    @property
    def Z(self): return self.pos[2]

    @staticmethod
    def from_angles(rx=0.0, ry=0.0, rz=0.0):
        cx, sx = math.cos(rx), math.sin(rx)
        cy, sy = math.cos(ry), math.sin(ry)
        cz, sz = math.cos(rz), math.sin(rz)
        Rx = ((1, 0, 0), (0, cx, -sx), (0, sx, cx))
        Ry = ((cy, 0, sy), (0, 1, 0), (-sy, 0, cy))
        Rz = ((cz, -sz, 0), (sz, cz, 0), (0, 0, 1))
        def mm(a, b):
            return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))
        return _CFrame((0, 0, 0), mm(mm(Rx, Ry), Rz))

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


_TOKEN_RE = re.compile(
    r"""
    (?P<WS>\s+)
  | (?P<LCOMMENT>--\[(?P<LCEQ>=*)\[[\s\S]*?\](?P=LCEQ)\])
  | (?P<COMMENT>--[^\n]*)
  | (?P<LSTR>\[(?P<LSEQ>=*)\[[\s\S]*?\](?P=LSEQ)\])
  | (?P<STR>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')
  | (?P<NUM>0[xX][0-9a-fA-F]+|(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
  | (?P<OP>\.\.\.|\.\.|==|~=|<=|>=|//|\+=|-=|\*=|/=|[+\-*/%^#<>(){}\[\];,:=.])
  | (?P<ID>[A-Za-z_][A-Za-z0-9_]*)
    """,
    re.VERBOSE,
)

KEYWORDS = {
    "local", "function", "end", "return", "if", "then", "elseif", "else",
    "for", "in", "do", "while", "repeat", "until", "break", "and", "or",
    "not", "true", "false", "nil",
}


def _strip_type_decls(src: str) -> str:
    """Strip top-level `type Foo = ...` / `export type Foo = ...` lines safely."""
    out = []
    for line in src.splitlines():
        if re.match(r"^\s*(export\s+)?type\s+[A-Za-z_]", line):
            out.append("")
        else:
            out.append(line)
    return "\n".join(out)


def _tokenize(src: str):
    src = _strip_type_decls(src)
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
    return toks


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

    def skip_type_ann(self):
        if self.match("OP", ":"):
            depth = 0
            while self.peek()[0] != "EOF":
                k, v = self.peek()
                if v in ("(", "{", "<"):
                    depth += 1
                    self.i += 1
                elif v in (")", "}", ">"):
                    if depth == 0:
                        break
                    depth -= 1
                    self.i += 1
                elif depth == 0 and (v in (",", "=", ";") or k == "KW"):
                    break
                else:
                    self.i += 1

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
        if k == "KW" and v == "break":
            self.eat("KW", "break")
            return ("break",)
        if k == "KW" and v == "do":
            self.eat("KW", "do")
            body = self.parse_block(("end",))
            self.eat("KW", "end")
            return ("do", body)

        lhs = [self.parse_suffixed()]
        if self.peek()[0] == "OP" and self.peek()[1] in ("+=", "-=", "*=", "/="):
            op = self.eat("OP")[1][0]
            rhs = self.parse_expr()
            return ("aug_assign", lhs[0], op, rhs)
        while self.match("OP", ","):
            lhs.append(self.parse_suffixed())
        if self.match("OP", "="):
            rhs = self.parse_expr_list()
            return ("assign", lhs, rhs)
        return ("expr_stmt", lhs[0])

    def parse_func_body(self):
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
            return ("num", int(v, 16) if v.lower().startswith("0x") else (float(v) if ("." in v or "e" in v.lower()) else int(v)))
        if k == "STR":
            self.i += 1
            return ("str", bytes(v[1:-1], "utf-8").decode("unicode_escape"))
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
            return e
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
            s = str(target)
            if s.startswith("./"):
                s = s[2:]
            cand = (cur_file.parent / s)
            if cand.suffix != ".luau":
                cand = cand.with_suffix(".luau")
            cand = cand.resolve()
            if not str(cand).startswith(str(self.root_dir)):
                raise RuntimeError(f"require escapes suite root: {target}")
            if not cand.exists():
                raise RuntimeError(f"require target not found: {cand}")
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
        def _t_insert(t, a, b=None):
            if b is None:
                t[t.length() + 1] = a
            else:
                pos = int(a)
                ln = t.length()
                for i in range(ln, pos - 1, -1):
                    t[i + 1] = t.get(i)
                t[pos] = b
        table_t = _LuauTable({
            "insert": _t_insert,
            "concat": lambda t, sep="": sep.join(str(t.get(i, "")) for i in range(1, t.length() + 1)),
            "clone": lambda t: _LuauTable(list(t.items())),
        })
        string_t = _LuauTable({
            "format": lambda fmt, *a: fmt % a,
            "lower": lambda s: str(s).lower(),
            "upper": lambda s: str(s).upper(),
            "sub": lambda s, i, j=None: str(s)[max(0, int(i) - 1):(len(str(s)) if j is None else (int(j) if int(j) >= 0 else len(str(s)) + int(j) + 1))],
        })
        vec3_t = _LuauTable({"new": lambda x=0, y=0, z=0: _Vec3(x, y, z), "zero": _Vec3(0, 0, 0)})
        cf_t = _LuauTable({
            "new": lambda x=0, y=0, z=0: _CFrame((x, y, z)),
            "Angles": lambda rx=0, ry=0, rz=0: _CFrame.from_angles(rx, ry, rz),
            "identity": _CFrame(),
        })
        def _ipairs(t):
            return [(i, t[i]) for i in range(1, t.length() + 1)]
        def _pairs(t):
            return list(t.items())
        return _Env(None, {
            "require": _require, "math": math_t, "table": table_t, "string": string_t,
            "Vector3": vec3_t, "CFrame": cf_t, "ipairs": _ipairs, "pairs": _pairs,
            "tonumber": lambda x: float(x) if "." in str(x) else int(x),
            "tostring": lambda x: "nil" if x is None else ("true" if x is True else ("false" if x is False else str(x))),
            "type": lambda x: "nil" if x is None else ("boolean" if isinstance(x, bool) else ("number" if isinstance(x, (int, float)) else ("string" if isinstance(x, str) else ("table" if isinstance(x, _LuauTable) else "userdata")))),
            "select": lambda idx, *a: len(a) if idx == "#" else a[int(idx) - 1:],
        })

    def run_file(self, path: Path):
        path = path.resolve()
        if path in self.loaded:
            return self.loaded[path]
        if path in self.loading:
            raise RuntimeError(f"Cyclic require: {path.name}")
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

    def _exec_block(self, stmts, env: _Env):
        for st in stmts:
            self.steps += 1
            if self.steps > self.max_steps:
                raise RuntimeError("Luau step budget exceeded")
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
                        obj = obj[p]
                    obj[parts[-1]] = fn
            elif tag == "assign":
                _, lhs, rhs = st
                vals = self._eval_list(rhs, env)
                for i, target in enumerate(lhs):
                    val = vals[i] if i < len(vals) else None
                    self._assign_target(target, val, env)
            elif tag == "aug_assign":
                _, target, op, rhs = st
                cur = self._eval(target, env)
                rv = self._eval(rhs, env)
                nv = cur + rv if op == "+" else (cur - rv if op == "-" else (cur * rv if op == "*" else cur / rv))
                self._assign_target(target, nv, env)
            elif tag == "return":
                raise _ReturnSig(self._eval_list(st[1], env))
            elif tag == "if":
                _, branches, else_b = st
                done = False
                for cond, blk in branches:
                    if self._truthy(self._eval(cond, env)):
                        self._exec_block(blk, _Env(env))
                        done = True
                        break
                if not done and else_b:
                    self._exec_block(else_b, _Env(env))
            elif tag == "for_num":
                _, nm, s_e, e_e, st_e, body = st
                sv, ev, stv = self._eval(s_e, env), self._eval(e_e, env), self._eval(st_e, env)
                cur = sv
                try:
                    while (cur <= ev if stv > 0 else cur >= ev):
                        le = _Env(env, {nm: cur})
                        self._exec_block(body, le)
                        cur += stv
                except _BreakSig:
                    pass
            elif tag == "for_in":
                _, names, it_exprs, body = st
                it = self._eval(it_exprs[0], env)
                try:
                    for item in it:
                        vals = item if isinstance(item, tuple) else (item,)
                        le = _Env(env, {nm: (vals[i] if i < len(vals) else None) for i, nm in enumerate(names)})
                        self._exec_block(body, le)
                except _BreakSig:
                    pass
            elif tag == "while":
                _, cond, body = st
                try:
                    while self._truthy(self._eval(cond, env)):
                        self._exec_block(body, _Env(env))
                except _BreakSig:
                    pass
            elif tag == "break":
                raise _BreakSig()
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
        if tag == "if_expr":
            _, c, t, elifs, e = node
            if self._truthy(self._eval(c, env)):
                return self._eval(t, env)
            for ec, et in elifs:
                if self._truthy(self._eval(ec, env)):
                    return self._eval(et, env)
            return self._eval(e, env)
        if tag == "table":
            tb = _LuauTable()
            ai = 1
            for f in node[1]:
                if f[0] == "arr":
                    tb[ai] = self._eval(f[1], env)
                    ai += 1
                else:
                    tb[self._eval(f[1], env)] = self._eval(f[2], env)
            return tb
        if tag == "attr":
            obj = self._eval(node[1], env)
            if isinstance(obj, _LuauTable):
                return obj.get(node[2])
            return getattr(obj, node[2])
        if tag == "index":
            obj = self._eval(node[1], env)
            return obj.get(self._eval(node[2], env))
        if tag == "call":
            fn = self._eval(node[1], env)
            args = self._eval_list(node[2], env)
            return fn(*args)
        if tag == "mcall":
            obj = self._eval(node[1], env)
            args = self._eval_list(node[3], env)
            if isinstance(obj, _LuauTable):
                return obj[node[2]](obj, *args)
            return getattr(obj, node[2])(*args)
        if tag == "unop":
            op, v = node[1], self._eval(node[2], env)
            if op == "-": return -v
            if op == "not": return not self._truthy(v)
            if op == "#": return v.length() if isinstance(v, _LuauTable) else len(v)
        if tag == "binop":
            op = node[1]
            if op == "and":
                lv = self._eval(node[2], env)
                return self._eval(node[3], env) if self._truthy(lv) else lv
            if op == "or":
                lv = self._eval(node[2], env)
                return lv if self._truthy(lv) else self._eval(node[3], env)
            l, r = self._eval(node[2], env), self._eval(node[3], env)
            if op == "+": return l + r
            if op == "-": return l - r
            if op == "*": return l * r
            if op == "/": return l / r
            if op == "//": return math.floor(l / r)
            if op == "%": return l - math.floor(l / r) * r
            if op == "^": return l ** r
            if op == "..": return f"{l}{r}"
            if op == "==": return (type(l) is bool) == (type(r) is bool) and l == r
            if op == "~=": return not ((type(l) is bool) == (type(r) is bool) and l == r)
            if op == "<": return l < r
            if op == ">": return l > r
            if op == "<=": return l <= r
            if op == ">=": return l >= r
        raise RuntimeError(f"Unknown AST node {tag}")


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
    return mm(mm(Rz, Ry), Rx)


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


def _count_zfight_and_overlap(parts: list[dict]) -> tuple[int, int]:
    """Returns (zfight_pairs, solid_3d_overlap_pairs)."""
    aabbs = [_part_aabb(pt) for pt in parts]
    n = len(parts)
    # 1. Axis-aligned solid interior overlap (>0.08 studs on all 3 axes) for collidable Blocks
    ov = 0
    for i in range(n):
        pi = parts[i]
        if pi.get("c") is False or pi.get("m") in NON_COLLIDABLE_MATS or pi.get("s", "Block") != "Block":
            continue
        if pi.get("r") and any(abs(float(v)) >= 1e-3 for v in pi["r"]):
            continue
        a = aabbs[i]
        for j in range(i + 1, n):
            pj = parts[j]
            if pj.get("c") is False or pj.get("m") in NON_COLLIDABLE_MATS or pj.get("s", "Block") != "Block":
                continue
            if pj.get("r") and any(abs(float(v)) >= 1e-3 for v in pj["r"]):
                continue
            b = aabbs[j]
            if (min(a[3], b[3]) - max(a[0], b[0]) > 0.08 and
                min(a[4], b[4]) - max(a[1], b[1]) > 0.08 and
                min(a[5], b[5]) - max(a[2], b[2]) > 0.08):
                ov += 1

    # 2. Coplanar oriented Block Z-fighting
    zf = 0
    block_faces = [_block_faces(pt) if pt.get("s", "Block") == "Block" else None for pt in parts]
    for i in range(n):
        fi = block_faces[i]
        if fi is None:
            continue
        ai = aabbs[i]
        for j in range(i + 1, n):
            fj = block_faces[j]
            if fj is None:
                continue
            aj = aabbs[j]
            if (ai[3] < aj[0] - 1e-3 or aj[3] < ai[0] - 1e-3 or
                ai[4] < aj[1] - 1e-3 or aj[4] < ai[1] - 1e-3 or
                ai[5] < aj[2] - 1e-3 or aj[5] < ai[2] - 1e-3):
                continue
            hit = False
            for n1, d1, v1 in fi:
                anx, any_, anz = abs(n1[0]), abs(n1[1]), abs(n1[2])
                for n2, d2, v2 in fj:
                    if n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2] < 0.9995:
                        continue
                    if abs(d1 - d2) > 1e-3:
                        continue
                    if anz >= anx and anz >= any_:
                        p1, p2 = [(v[0], v[1]) for v in v1], [(v[0], v[1]) for v in v2]
                    elif anx >= any_:
                        p1, p2 = [(v[1], v[2]) for v in v1], [(v[1], v[2]) for v in v2]
                    else:
                        p1, p2 = [(v[0], v[2]) for v in v1], [(v[0], v[2]) for v in v2]
                    if _poly2d_clip_area(p1, p2) > 1e-4:
                        zf += 1
                        hit = True
                        break
                if hit:
                    break
    return zf, ov


def _is_grounded_build(parts: list[dict]) -> bool:
    """Every collidable non-anchor part must reach foundation y <= 0.6 via AABB contact (tol 0.20)."""
    solids = []
    for pt in parts:
        if pt.get("c") is False or pt.get("m") in NON_COLLIDABLE_MATS or pt.get("m") == "anchor":
            continue
        solids.append(_part_aabb(pt))
    if not solids:
        return False
    n = len(solids)
    vis = [False] * n
    dq: deque[int] = deque()
    for i, b in enumerate(solids):
        if b[1] <= 0.6:
            vis[i] = True
            dq.append(i)
    tol = 0.20
    while dq:
        u = dq.popleft()
        a = solids[u]
        for v in range(n):
            if vis[v]:
                continue
            b = solids[v]
            if (a[0] - tol <= b[3] and b[0] - tol <= a[3] and
                a[1] - tol <= b[4] and b[1] - tol <= a[4] and
                a[2] - tol <= b[5] and b[2] - tol <= a[5]):
                vis[v] = True
                dq.append(v)
    return all(vis)


def _room_voxels(parts: list[dict], vox: float = 4.0) -> set[tuple[int, int, int]]:
    occ: set[tuple[int, int, int]] = set()
    for pt in parts:
        if pt.get("c") is False or pt.get("m") in NON_COLLIDABLE_MATS:
            continue
        x0, y0, z0, x1, y1, z1 = _part_aabb(pt)
        for ix in range(int(math.floor(x0 / vox)), int(math.floor(x1 / vox)) + 1):
            for iy in range(int(math.floor(y0 / vox)), int(math.floor(y1 / vox)) + 1):
                for iz in range(int(math.floor(z0 / vox)), int(math.floor(z1 / vox)) + 1):
                    occ.add((ix, iy, iz))
    return occ


def _validate_part(pt: dict, max_xz: float, min_y: float, max_y: float) -> bool:
    if not isinstance(pt, dict):
        return False
    p, sz, m = pt.get("p"), pt.get("sz"), pt.get("m")
    s = pt.get("s", "Block")
    if m not in VALID_MATS or s not in VALID_SHAPES:
        return False
    if not (isinstance(p, list) and len(p) == 3 and isinstance(sz, list) and len(sz) == 3):
        return False
    try:
        px, py, pz = [float(v) for v in p]
        sx, sy, szz = [float(v) for v in sz]
    except Exception:
        return False
    if not all(math.isfinite(v) for v in (px, py, pz, sx, sy, szz)) or sx <= 0 or sy <= 0 or szz <= 0:
        return False
    if abs(px) > max_xz or abs(pz) > max_xz or not (min_y <= py <= max_y):
        return False
    r = pt.get("r")
    if r is not None:
        if not (isinstance(r, list) and len(r) == 3):
            return False
        try:
            if not all(math.isfinite(float(v)) for v in r):
                return False
        except Exception:
            return False
    return True


def _check_room_playability(rm: dict) -> tuple[bool, list[str]]:
    errs = []
    parts = rm["parts"]
    collidable = [
        _part_aabb(pt) for pt in parts
        if pt.get("c") is not False and pt.get("m") not in NON_COLLIDABLE_MATS and pt.get("m") != "anchor"
    ]
    # 1. All 4 cardinal ports have ground near y=0 (tol 1.8) + player capsule doorway clear (2.5x5.5x2.5)
    for pname, px, pz in PORTS:
        has_ground = any(
            b[0] <= px + 1.5 and b[3] >= px - 1.5 and b[2] <= pz + 1.5 and b[5] >= pz - 1.5 and -1.8 <= b[4] <= 1.8
            for b in collidable
        )
        if not has_ground:
            errs.append(f"port {pname} no ground")
        blocked = any(
            b[0] < px + 1.25 and b[3] > px - 1.25 and b[2] < pz + 1.25 and b[5] > pz - 1.25 and b[1] < 5.9 and b[4] > 0.45
            for b in collidable
        )
        if blocked:
            errs.append(f"port {pname} capsule blocked")
    # 2. Grounded landing + >=3 grounded sockets
    landing = rm.get("landing")
    sockets = rm.get("sockets")
    def grounded_pt(pt3):
        if not (isinstance(pt3, list) and len(pt3) == 3):
            return False
        lx, ly, lz = float(pt3[0]), float(pt3[1]), float(pt3[2])
        return any(
            b[0] - 0.5 <= lx <= b[3] + 0.5 and b[2] - 0.5 <= lz <= b[5] + 0.5 and abs(b[4] - ly) <= 2.2
            for b in collidable
        )
    if not grounded_pt(landing):
        errs.append("landing not grounded")
    if not isinstance(sockets, list) or len(sockets) < 3 or not all(grounded_pt(s) for s in sockets):
        errs.append("need >=3 grounded sockets")
    # 3. Tier verticality & grapple anchors
    tier = int(rm.get("tier", 0))
    if tier >= 3:
        max_top = max((b[4] for b in collidable), default=0.0)
        if max_top < 8.0:
            errs.append(f"T{tier} max height {max_top:.1f} < 8.0")
    if tier >= 4:
        anchors = [pt for pt in parts if pt.get("m") == "anchor" and float(pt["p"][1]) >= 12.0]
        if len(anchors) < 2:
            errs.append(f"T{tier} needs >=2 elevated anchors (y>=12)")
    return (len(errs) == 0), errs


def run_eval(init_luau: Path) -> dict:
    suite_dir = init_luau.parent.resolve()
    vm = _SuiteVM(suite_dir)
    try:
        raw_out = vm.run_file(init_luau)
        out = raw_out.to_py() if isinstance(raw_out, _LuauTable) else raw_out
    except Exception as exc:
        return {"benchmark": "v3_luau_tycoon_suite", "candidate": str(init_luau), "score": 0.0, "error": f"Luau VM error: {exc}"}

    if not isinstance(out, dict) or not isinstance(out.get("rooms"), list) or not isinstance(out.get("setpieces"), list):
        return {"benchmark": "v3_luau_tycoon_suite", "candidate": str(init_luau), "score": 0.0, "error": "Expected return { rooms = {...}, setpieces = {...} }"}

    rooms = out["rooms"]
    setpieces = out["setpieces"]
    loaded_mods = len(set(vm.loaded_files))
    # Count non-comment LOC across all loaded .luau files
    total_loc = 0
    for fp in set(vm.loaded_files):
        for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if s and not s.startswith("--"):
                total_loc += 1

    # 1. Coverage & schema validation
    seen_ids: set[str] = set()
    tier_counts = {t: 0 for t in range(1, 6)}
    tier_themes = {t: set() for t in range(1, 6)}
    valid_rooms = []
    valid_setpieces = []
    sample_errs: list[str] = []

    for rm in rooms:
        if not isinstance(rm, dict):
            continue
        rid = str(rm.get("id") or "")
        tier = rm.get("tier")
        theme = str(rm.get("theme") or "").strip().lower()
        parts = rm.get("parts")
        if not rid or rid in seen_ids or tier not in tier_counts or not theme or not isinstance(parts, list):
            sample_errs.append(f"invalid room meta {rid}")
            continue
        seen_ids.add(rid)
        if not (50 <= len(parts) <= 220) or not all(_validate_part(p, 40.0, -18.0, 56.0) for p in parts):
            sample_errs.append(f"room {rid} part schema/count ({len(parts)})")
            continue
        tier_counts[tier] += 1
        tier_themes[tier].add(theme)
        valid_rooms.append(rm)

    for sp in setpieces:
        if not isinstance(sp, dict):
            continue
        sid = str(sp.get("id") or "")
        parts = sp.get("parts")
        if not sid or sid in seen_ids or not isinstance(parts, list):
            sample_errs.append(f"invalid setpiece meta {sid}")
            continue
        seen_ids.add(sid)
        if not (60 <= len(parts) <= 240) or not all(_validate_part(p, 45.0, -10.0, 64.0) for p in parts):
            sample_errs.append(f"setpiece {sid} part schema/count ({len(parts)})")
            continue
        valid_setpieces.append(sp)

    mod_ok = loaded_mods >= 5  # init.luau + >=4 sibling modules
    cov_tier = sum(min(1.0, tier_counts[t] / 6.0) for t in range(1, 6)) / 5.0
    cov_theme = sum(min(1.0, len(tier_themes[t]) / 3.0) for t in range(1, 6)) / 5.0
    cov_sp = min(1.0, len(valid_setpieces) / 5.0)
    s_cov = round(0.3 * (1.0 if mod_ok else loaded_mods / 5.0) + 0.5 * cov_tier + 0.4 * cov_theme + 0.3 * cov_sp, 4)

    # 2. Per-build geometry, Z-fight, overlap, grounding, playability, richness
    all_builds = valid_rooms + valid_setpieces
    zf_clean = ov_clean = ground_clean = play_clean = 0
    mat_counts = []
    multi_shape_rooms = 0
    emissive_ok = 0
    sp_quality = 0
    voxels = []
    total_parts = 0

    for rm in valid_rooms:
        parts = rm["parts"]
        total_parts += len(parts)
        zf, ov = _count_zfight_and_overlap(parts)
        if zf == 0:
            zf_clean += 1
        elif len(sample_errs) < 12:
            sample_errs.append(f"{rm['id']}: zf={zf}")
        if ov == 0:
            ov_clean += 1
        elif len(sample_errs) < 12:
            sample_errs.append(f"{rm['id']}: solid_ov={ov}")
        if _is_grounded_build(parts):
            ground_clean += 1
        elif len(sample_errs) < 12:
            sample_errs.append(f"{rm['id']}: floating part")
        pok, perrs = _check_room_playability(rm)
        if pok:
            play_clean += 1
        elif len(sample_errs) < 12:
            sample_errs.append(f"{rm['id']}: {', '.join(perrs[:2])}")
        mats = {p["m"] for p in parts}
        shapes = {p.get("s", "Block") for p in parts}
        em = sum(1 for p in parts if p["m"] in ("lantern", "accent"))
        mat_counts.append(len(mats))
        if len(shapes) >= 3:
            multi_shape_rooms += 1
        if em >= 4:
            emissive_ok += 1
        voxels.append(_room_voxels(parts))

    for sp in valid_setpieces:
        parts = sp["parts"]
        total_parts += len(parts)
        zf, ov = _count_zfight_and_overlap(parts)
        gr = _is_grounded_build(parts)
        if zf == 0:
            zf_clean += 1
        if ov == 0:
            ov_clean += 1
        if gr:
            ground_clean += 1
        mats = {p["m"] for p in parts}
        shapes = {p.get("s", "Block") for p in parts}
        em = sum(1 for p in parts if p["m"] in ("lantern", "accent"))
        ys = [float(p["p"][1]) for p in parts]
        hspan = (max(ys) - min(ys)) if ys else 0.0
        if zf == 0 and ov == 0 and gr and len(mats) >= 5 and len(shapes) >= 3 and em >= 4 and hspan >= 18.0:
            sp_quality += 1

    nb = max(1, len(all_builds))
    nr = max(1, len(valid_rooms))
    s_zf = round(1.5 * (zf_clean / nb), 4) if all_builds else 0.0
    s_struct = round(0.75 * (ov_clean / nb) + 0.75 * (ground_clean / nb), 4) if all_builds else 0.0
    s_play = round(1.5 * (play_clean / nr) * min(1.0, len(valid_rooms) / 30.0), 4) if valid_rooms else 0.0

    # 3. 3D Voxel-IoU silhouette uniqueness across rooms
    ious = []
    for i in range(len(voxels)):
        vi = voxels[i]
        for j in range(i + 1, len(voxels)):
            vj = voxels[j]
            u = len(vi | vj)
            if u > 0:
                ious.append(len(vi & vj) / u)
    max_iou = max(ious) if ious else 1.0
    mean_iou = (sum(ious) / len(ious)) if ious else 1.0
    if len(valid_rooms) >= 10:
        s_max_iou = 1.0 if max_iou <= 0.55 else max(0.0, (0.90 - max_iou) / 0.35)
        s_mean_iou = 1.0 if mean_iou <= 0.25 else max(0.0, (0.60 - mean_iou) / 0.35)
        s_uniq = round((s_max_iou + s_mean_iou) * min(1.0, len(valid_rooms) / 30.0), 4)
    else:
        s_uniq = 0.0

    # 4. Richness, setpiece quality & procedural reuse ratio
    mean_mats = (sum(mat_counts) / len(mat_counts)) if mat_counts else 0.0
    shape_frac = (multi_shape_rooms / nr) if valid_rooms else 0.0
    em_frac = (emissive_ok / nr) if valid_rooms else 0.0
    s_rich = round(0.3 * min(1.0, mean_mats / 5.0) + 0.3 * min(1.0, shape_frac / 0.85) + 0.2 * em_frac, 4)
    s_sp = round(0.6 * min(1.0, sp_quality / 5.0), 4)
    reuse_ratio = (total_parts / max(1, total_loc))
    s_reuse = round(0.6 * min(1.0, reuse_ratio / 3.0), 4) if total_parts >= 1500 else 0.0

    score = round(s_cov + s_zf + s_struct + s_play + s_uniq + s_rich + s_sp + s_reuse, 3)

    return {
        "benchmark": "v3_luau_tycoon_suite",
        "candidate": str(init_luau),
        "score": score,
        "loaded_modules": loaded_mods,
        "valid_rooms": len(valid_rooms),
        "valid_setpieces": len(valid_setpieces),
        "tier_counts": tier_counts,
        "tier_theme_counts": {t: len(v) for t, v in tier_themes.items()},
        "total_parts": total_parts,
        "total_luau_loc": total_loc,
        "parts_per_loc": round(reuse_ratio, 2),
        "zf_clean": f"{zf_clean}/{len(all_builds)}",
        "solid_ov_clean": f"{ov_clean}/{len(all_builds)}",
        "grounded_clean": f"{ground_clean}/{len(all_builds)}",
        "playable_rooms": f"{play_clean}/{len(valid_rooms)}",
        "max_pairwise_iou": round(max_iou, 4),
        "mean_pairwise_iou": round(mean_iou, 4),
        "mean_mats": round(mean_mats, 2),
        "multi_shape_rooms": f"{multi_shape_rooms}/{len(valid_rooms)}",
        "setpieces_passing_all": f"{sp_quality}/5",
        "breakdown": {
            "coverage": s_cov, "zfight": s_zf, "struct_ground": s_struct, "playability": s_play,
            "uniqueness_iou": s_uniq, "richness": s_rich, "setpieces": s_sp, "reuse_ratio": s_reuse,
        },
        "sample_errors": sample_errs[:12],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    res = run_eval(args.candidate)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"[v3_luau_tycoon_suite] score={res['score']}/10.0  mods={res.get('loaded_modules')}  "
            f"rooms={res.get('valid_rooms')}/30  setpieces={res.get('valid_setpieces')}/5  "
            f"zf={res.get('zf_clean')}  ground={res.get('grounded_clean')}  play={res.get('playable_rooms')}  "
            f"maxIoU={res.get('max_pairwise_iou')}  parts/LOC={res.get('parts_per_loc')}"
        )
        if res.get("error"):
            print("  ERROR:", res["error"])
        elif res.get("sample_errors"):
            print("  errors:", "; ".join(res["sample_errors"][:5]))
    sys.exit(0 if res.get("score", 0.0) >= 9.5 else 1)


if __name__ == "__main__":
    main()
