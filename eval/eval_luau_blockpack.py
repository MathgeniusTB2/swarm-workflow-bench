#!/usr/bin/env python3
"""Locked Deterministic Eval Harness for `tycoon_luau_blockpack`.

Pure-Python Luau evaluator & static/geometric validator (zero external `lua`
binary required) for a procedural Roblox Luau block-preset module (`TierPack.luau`)
matching `tools/validate_blocks.py` + `HANDOFF.md` visual polish requirements.

Scoring (0.0 - 10.0):
  - Clean Luau parse/eval, >=8 unique presets covering all 5 Tiers (T1..T5): 2.0 pts
  - `validate_blocks.py` contract (part count 18..95, valid mats/shapes, +sz, in-bounds): 2.0 pts
  - Port ground support & port clearance (N/S/E/W) + >=2 grounded sockets + grounded landing: 2.0 pts
  - Zero coplanar oriented `Block` Z-fighting across all presets: 2.0 pts
  - Visual polish criteria (>=4 mats, >=2 shapes, emissive accents, T4/T5 grapple anchors): 2.0 pts
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

VALID_MATS = {
    "sand", "wood", "slate", "metal", "steel", "gold", "dark",
    "stone", "water", "leaf", "glass", "lantern", "accent", "anchor",
}
VALID_SHAPES = {"Block", "Cyl", "Ball", "Wedge"}
PORTS = [("N", 0.0, -29.0), ("S", 0.0, 29.0), ("E", 29.0, 0.0), ("W", -29.0, 0.0)]
NON_COLLIDABLE_MATS = {"water", "leaf", "glass", "lantern", "accent"}


class _LuauTable(dict):
    def __init__(self, items=None):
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
            return True
        return False

    def skip_type_ann(self):
        if self.peek() == ("OP", ":"):
            self.eat()
            depth = 0
            while True:
                t = self.peek()
                if t[0] == "EOF":
                    break
                if t[1] in ("{", "(", "<"):
                    depth += 1
                    self.i += 1
                elif t[1] in ("}", ")", ">"):
                    if depth == 0:
                        break
                    depth -= 1
                    self.i += 1
                elif depth == 0 and (t[1] in ("=", ",", ";", ")") or t[0] == "KW"):
                    break
                else:
                    self.i += 1

    def parse_block(self, stops=("EOF",)):
        stmts = []
        while True:
            t = self.peek()
            if t[0] == "EOF" or (t[0] == "KW" and t[1] in stops):
                break
            if t == ("OP", ";"):
                self.eat()
                continue
            stmts.append(self.parse_stmt())
        return stmts

    def parse_stmt(self):
        t = self.peek()
        if t == ("KW", "local"):
            self.eat()
            if self.match("KW", "function"):
                name = self.eat("ID")[1]
                fn = self.parse_func_body()
                return ("local_fn", name, fn)
            names = [self.eat("ID")[1]]
            self.skip_type_ann()
            while self.match("OP", ","):
                names.append(self.eat("ID")[1])
                self.skip_type_ann()
            exprs = []
            if self.match("OP", "="):
                exprs = self.parse_expr_list()
            return ("local", names, exprs)
        if t == ("KW", "function"):
            self.eat()
            name = [self.eat("ID")[1]]
            while self.match("OP", "."):
                name.append(self.eat("ID")[1])
            fn = self.parse_func_body()
            return ("fn_def", name, fn)
        if t == ("KW", "return"):
            self.eat()
            nt = self.peek()
            if nt[0] == "EOF" or nt[1] in ("end", "else", "elseif", "until", ";"):
                return ("return", [])
            return ("return", self.parse_expr_list())
        if t == ("KW", "if"):
            self.eat()
            branches = []
            cond = self.parse_expr()
            self.eat("KW", "then")
            body = self.parse_block(("elseif", "else", "end"))
            branches.append((cond, body))
            while self.match("KW", "elseif"):
                c = self.parse_expr()
                self.eat("KW", "then")
                b = self.parse_block(("elseif", "else", "end"))
                branches.append((c, b))
            else_body = []
            if self.match("KW", "else"):
                else_body = self.parse_block(("end",))
            self.eat("KW", "end")
            return ("if", branches, else_body)
        if t == ("KW", "for"):
            self.eat()
            var = self.eat("ID")[1]
            self.skip_type_ann()
            if self.match("OP", "="):
                start = self.parse_expr()
                self.eat("OP", ",")
                stop = self.parse_expr()
                step = self.parse_expr() if self.match("OP", ",") else ("num", 1)
                self.eat("KW", "do")
                body = self.parse_block(("end",))
                self.eat("KW", "end")
                return ("for_num", var, start, stop, step, body)
            vars_ = [var]
            while self.match("OP", ","):
                vars_.append(self.eat("ID")[1])
                self.skip_type_ann()
            self.eat("KW", "in")
            iters = self.parse_expr_list()
            self.eat("KW", "do")
            body = self.parse_block(("end",))
            self.eat("KW", "end")
            return ("for_in", vars_, iters, body)
        if t == ("KW", "while"):
            self.eat()
            cond = self.parse_expr()
            self.eat("KW", "do")
            body = self.parse_block(("end",))
            self.eat("KW", "end")
            return ("while", cond, body)
        if t == ("KW", "break"):
            self.eat()
            return ("break",)
        if t == ("KW", "do"):
            self.eat()
            body = self.parse_block(("end",))
            self.eat("KW", "end")
            return ("do", body)

        lhs = self.parse_suffixed()
        if self.peek()[1] in ("=", ",", "+=", "-=", "*=", "/="):
            op = self.peek()[1]
            if op in ("+=", "-=", "*=", "/="):
                self.eat()
                rhs = self.parse_expr()
                return ("aug_assign", lhs, op[0], rhs)
            targets = [lhs]
            while self.match("OP", ","):
                targets.append(self.parse_suffixed())
            self.eat("OP", "=")
            exprs = self.parse_expr_list()
            return ("assign", targets, exprs)
        return ("expr", lhs)

    def parse_func_body(self):
        self.eat("OP", "(")
        params = []
        if not self.match("OP", ")"):
            while True:
                if self.match("OP", "..."):
                    params.append("...")
                    break
                params.append(self.eat("ID")[1])
                self.skip_type_ann()
                if not self.match("OP", ","):
                    break
            self.eat("OP", ")")
        self.skip_type_ann()
        body = self.parse_block(("end",))
        self.eat("KW", "end")
        return ("func", params, body)

    def parse_expr_list(self):
        out = [self.parse_expr()]
        while self.match("OP", ","):
            out.append(self.parse_expr())
        return out

    def parse_expr(self):
        return self.parse_or()

    def parse_or(self):
        e = self.parse_and()
        while self.match("KW", "or"):
            e = ("bin", "or", e, self.parse_and())
        return e

    def parse_and(self):
        e = self.parse_cmp()
        while self.match("KW", "and"):
            e = ("bin", "and", e, self.parse_cmp())
        return e

    def parse_cmp(self):
        e = self.parse_concat()
        while self.peek()[1] in ("==", "~=", "<", "<=", ">", ">="):
            op = self.eat()[1]
            e = ("bin", op, e, self.parse_concat())
        return e

    def parse_concat(self):
        e = self.parse_add()
        if self.match("OP", ".."):
            return ("bin", "..", e, self.parse_concat())
        return e

    def parse_add(self):
        e = self.parse_mul()
        while self.peek()[1] in ("+", "-"):
            op = self.eat()[1]
            e = ("bin", op, e, self.parse_mul())
        return e

    def parse_mul(self):
        e = self.parse_unary()
        while self.peek()[1] in ("*", "/", "//", "%"):
            op = self.eat()[1]
            e = ("bin", op, e, self.parse_unary())
        return e

    def parse_unary(self):
        if self.peek() in (("OP", "-"), ("OP", "#"), ("KW", "not")):
            op = self.eat()[1]
            return ("un", op, self.parse_unary())
        return self.parse_pow()

    def parse_pow(self):
        e = self.parse_suffixed()
        if self.match("OP", "^"):
            return ("bin", "^", e, self.parse_unary())
        return e

    def parse_suffixed(self):
        e = self.parse_primary()
        while True:
            t = self.peek()
            if t == ("OP", "."):
                self.eat()
                k = self.eat("ID")[1]
                e = ("index", e, ("str", k))
            elif t == ("OP", "["):
                self.eat()
                k = self.parse_expr()
                self.eat("OP", "]")
                e = ("index", e, k)
            elif t == ("OP", "("):
                self.eat()
                args = [] if self.peek() == ("OP", ")") else self.parse_expr_list()
                self.eat("OP", ")")
                e = ("call", e, args)
            elif t == ("OP", "{"):
                e = ("call", e, [self.parse_table()])
            elif t[0] in ("STR", "LSTR"):
                e = ("call", e, [self.parse_primary()])
            else:
                break
        return e

    def parse_primary(self):
        t = self.peek()
        if t[0] == "NUM":
            self.eat()
            s = t[1]
            return ("num", int(s, 16) if s.lower().startswith("0x") else float(s))
        if t[0] == "STR":
            self.eat()
            return ("str", bytes(t[1][1:-1], "utf-8").decode("unicode_escape"))
        if t[0] == "LSTR":
            self.eat()
            m = re.match(r"^\[(=*)\[([\s\S]*)\]\1\]$", t[1])
            return ("str", m.group(2))
        if t == ("KW", "true"):
            self.eat(); return ("bool", True)
        if t == ("KW", "false"):
            self.eat(); return ("bool", False)
        if t == ("KW", "nil"):
            self.eat(); return ("nil", None)
        if t == ("KW", "function"):
            self.eat(); return self.parse_func_body()
        if t == ("OP", "{"):
            return self.parse_table()
        if t == ("OP", "("):
            self.eat()
            e = self.parse_expr()
            self.eat("OP", ")")
            return e
        if t[0] == "ID":
            self.eat()
            return ("var", t[1])
        raise SyntaxError(f"Unexpected token {t}")

    def parse_table(self):
        self.eat("OP", "{")
        fields = []
        while not self.match("OP", "}"):
            if self.match("OP", "["):
                k = self.parse_expr()
                self.eat("OP", "]")
                self.eat("OP", "=")
                v = self.parse_expr()
                fields.append((k, v))
            elif self.peek()[0] == "ID" and self.peek(1) == ("OP", "="):
                k = ("str", self.eat("ID")[1])
                self.eat("OP", "=")
                v = self.parse_expr()
                fields.append((k, v))
            else:
                fields.append((None, self.parse_expr()))
            if not (self.match("OP", ",") or self.match("OP", ";")):
                self.eat("OP", "}")
                break
        return ("table", fields)


def _eval_luau(src: str):
    toks = _tokenize(src)
    stmts = _Parser(toks).parse_block()

    def _tbl_insert(t, a, b=None):
        if b is None:
            t[t.length() + 1] = a
        else:
            pos = int(a)
            ln = t.length()
            for i in range(ln, pos - 1, -1):
                t[i + 1] = t[i]
            t[pos] = b

    math_tbl = _LuauTable([
        ("pi", math.pi), ("huge", float("inf")),
        ("abs", abs), ("floor", math.floor), ("ceil", math.ceil),
        ("sqrt", lambda x: math.sqrt(x) if x >= 0 else float("nan")),
        ("sin", math.sin), ("cos", math.cos), ("tan", math.tan),
        ("rad", math.radians), ("deg", math.degrees),
        ("atan2", math.atan2), ("min", min), ("max", max),
        ("clamp", lambda x, lo, hi: max(lo, min(hi, x))),
        ("round", lambda x: math.floor(x + 0.5) if x >= 0 else math.ceil(x - 0.5)),
    ])
    table_tbl = _LuauTable([("insert", _tbl_insert)])
    string_tbl = _LuauTable([
        ("format", lambda fmt, *a: fmt % a),
    ])

    def _ipairs(t):
        return [(i, t[i]) for i in range(1, t.length() + 1)]

    def _pairs(t):
        return list(t.items())

    glob = {
        "math": math_tbl,
        "table": table_tbl,
        "string": string_tbl,
        "ipairs": _ipairs,
        "pairs": _pairs,
        "tostring": lambda x: "nil" if x is None else str(x),
        "tonumber": lambda x: float(x) if isinstance(x, (int, float, str)) else None,
        "type": lambda x: "nil" if x is None else ("boolean" if isinstance(x, bool) else ("number" if isinstance(x, (int, float)) else ("string" if isinstance(x, str) else ("table" if isinstance(x, _LuauTable) else "function")))),
    }

    def lookup(env, name):
        for sc in reversed(env):
            if name in sc:
                return sc[name]
        return None

    def assign_var(env, name, val):
        for sc in reversed(env):
            if name in sc:
                sc[name] = val
                return
        env[0][name] = val

    def truthy(v):
        return v is not None and v is not False

    def eval_expr(node, env):
        k = node[0]
        if k in ("num", "str", "bool", "nil"):
            return node[1]
        if k == "var":
            return lookup(env, node[1])
        if k == "table":
            t = _LuauTable()
            arr_i = 1
            for fk, fv in node[1]:
                val = eval_expr(fv, env)
                if fk is None:
                    t[arr_i] = val
                    arr_i += 1
                else:
                    t[eval_expr(fk, env)] = val
            return t
        if k == "index":
            obj = eval_expr(node[1], env)
            key = eval_expr(node[2], env)
            return obj.get(key) if isinstance(obj, _LuauTable) else None
        if k == "un":
            v = eval_expr(node[2], env)
            if node[1] == "-": return -v
            if node[1] == "not": return not truthy(v)
            if node[1] == "#": return v.length() if isinstance(v, _LuauTable) else len(v)
        if k == "bin":
            op = node[1]
            if op == "and":
                a = eval_expr(node[2], env)
                return eval_expr(node[3], env) if truthy(a) else a
            if op == "or":
                a = eval_expr(node[2], env)
                return a if truthy(a) else eval_expr(node[3], env)
            a = eval_expr(node[2], env)
            b = eval_expr(node[3], env)
            if op == "+": return a + b
            if op == "-": return a - b
            if op == "*": return a * b
            if op == "/": return a / b if b != 0 else float("inf")
            if op == "//": return a // b
            if op == "%": return a % b
            if op == "^": return a ** b
            if op == "..": return f"{a}{b}"
            if op == "==": return a == b
            if op == "~=": return a != b
            if op == "<": return a < b
            if op == "<=": return a <= b
            if op == ">": return a > b
            if op == ">=": return a >= b
        if k == "func":
            _, params, body = node
            closure = list(env)
            def _fn(*args):
                sc = {}
                for pi, pn in enumerate(params):
                    if pn == "...":
                        break
                    sc[pn] = args[pi] if pi < len(args) else None
                try:
                    exec_block(body, closure + [sc])
                except _ReturnSig as r:
                    return r.vals[0] if r.vals else None
                return None
            return _fn
        if k == "call":
            fn = eval_expr(node[1], env)
            args = [eval_expr(a, env) for a in node[2]]
            return fn(*args)
        raise RuntimeError(f"Unknown expr {k}")

    def set_target(tgt, val, env):
        if tgt[0] == "var":
            assign_var(env, tgt[1], val)
        elif tgt[0] == "index":
            obj = eval_expr(tgt[1], env)
            key = eval_expr(tgt[2], env)
            obj[key] = val

    def exec_block(block, env):
        env = env + [{}]
        for st in block:
            k = st[0]
            if k == "local":
                vals = [eval_expr(e, env) for e in st[2]]
                for i, nm in enumerate(st[1]):
                    env[-1][nm] = vals[i] if i < len(vals) else None
            elif k == "local_fn":
                env[-1][st[1]] = None
                env[-1][st[1]] = eval_expr(st[2], env)
            elif k == "fn_def":
                fn = eval_expr(st[2], env)
                if len(st[1]) == 1:
                    assign_var(env, st[1][0], fn)
                else:
                    obj = lookup(env, st[1][0])
                    for p in st[1][1:-1]:
                        obj = obj[p]
                    obj[st[1][-1]] = fn
            elif k == "assign":
                vals = [eval_expr(e, env) for e in st[2]]
                for i, tgt in enumerate(st[1]):
                    set_target(tgt, vals[i] if i < len(vals) else None, env)
            elif k == "aug_assign":
                cur = eval_expr(st[1], env)
                rhs = eval_expr(st[3], env)
                op = st[2]
                nv = cur + rhs if op == "+" else (cur - rhs if op == "-" else (cur * rhs if op == "*" else cur / rhs))
                set_target(st[1], nv, env)
            elif k == "return":
                raise _ReturnSig([eval_expr(e, env) for e in st[1]])
            elif k == "if":
                ran = False
                for c, b in st[1]:
                    if truthy(eval_expr(c, env)):
                        exec_block(b, env)
                        ran = True
                        break
                if not ran and st[2]:
                    exec_block(st[2], env)
            elif k == "for_num":
                v, s, e, step, b = st[1], eval_expr(st[2], env), eval_expr(st[3], env), eval_expr(st[4], env), st[5]
                cur = s
                while (step > 0 and cur <= e + 1e-12) or (step < 0 and cur >= e - 1e-12):
                    try:
                        exec_block(b, env + [{v: int(cur) if float(cur).is_integer() else cur}])
                    except _BreakSig:
                        break
                    cur += step
            elif k == "for_in":
                seq = eval_expr(st[2][0], env)
                for item in seq:
                    sc = {}
                    if isinstance(item, tuple):
                        for i, vn in enumerate(st[1]):
                            sc[vn] = item[i] if i < len(item) else None
                    else:
                        sc[st[1][0]] = item
                    try:
                        exec_block(st[3], env + [sc])
                    except _BreakSig:
                        break
            elif k == "while":
                guard = 0
                while truthy(eval_expr(st[1], env)):
                    guard += 1
                    if guard > 50000:
                        raise RuntimeError("Loop limit exceeded")
                    try:
                        exec_block(st[2], env)
                    except _BreakSig:
                        break
            elif k == "break":
                raise _BreakSig()
            elif k == "do":
                exec_block(st[1], env)
            elif k == "expr":
                eval_expr(st[1], env)

    try:
        exec_block(stmts, [glob])
    except _ReturnSig as r:
        v = r.vals[0] if r.vals else None
        return v.to_py() if isinstance(v, _LuauTable) else v
    return None


def _rot_xyz_deg(rx, ry, rz):
    cx, sx = math.cos(math.radians(rx)), math.sin(math.radians(rx))
    cy, sy = math.cos(math.radians(ry)), math.sin(math.radians(ry))
    cz, sz = math.cos(math.radians(rz)), math.sin(math.radians(rz))
    return (
        (cy*cz, -cy*sz, sy),
        (sx*sy*cz + cx*sz, -sx*sy*sz + cx*cz, -sx*cy),
        (-cx*sy*cz + sx*sz, cx*sy*sz + sx*cz, cx*cy),
    )


def _block_faces(p, sz, rot):
    R = _rot_xyz_deg(*rot) if rot else ((1,0,0),(0,1,0),(0,0,1))
    px, py, pz = p
    hx, hy, hz = sz[0]*0.5, sz[1]*0.5, sz[2]*0.5
    ex = (R[0][0], R[1][0], R[2][0])
    ey = (R[0][1], R[1][1], R[2][1])
    ez = (R[0][2], R[1][2], R[2][2])
    faces = []
    for n, sgn, c_off, ua, uh, va, vh in [
        (ex,  1, hx, ey, hy, ez, hz), (ex, -1, -hx, ey, hy, ez, hz),
        (ey,  1, hy, ex, hx, ez, hz), (ey, -1, -hy, ex, hx, ez, hz),
        (ez,  1, hz, ex, hx, ey, hy), (ez, -1, -hz, ex, hx, ey, hy),
    ]:
        nx, ny, nz = n[0]*sgn, n[1]*sgn, n[2]*sgn
        fc = (px + n[0]*c_off, py + n[1]*c_off, pz + n[2]*c_off)
        pts = [
            (fc[0] + ua[0]*su*uh + va[0]*sv*vh, fc[1] + ua[1]*su*uh + va[1]*sv*vh, fc[2] + ua[2]*su*uh + va[2]*sv*vh)
            for su, sv in ((-1,-1),(1,-1),(1,1),(-1,1))
        ]
        faces.append(((nx, ny, nz), fc, pts))
    return faces


def _poly2d_overlap(p1, p2) -> float:
    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
    def area(poly):
        if len(poly) < 3: return 0.0
        return abs(sum(poly[i][0]*poly[(i+1)%len(poly)][1] - poly[(i+1)%len(poly)][0]*poly[i][1] for i in range(len(poly)))) * 0.5
    if cross(p2[0], p2[1], p2[2]) < 0:
        p2 = list(reversed(p2))
    poly = list(p1)
    for i in range(len(p2)):
        a, b = p2[i], p2[(i+1)%len(p2)]
        inp = poly; poly = []
        if not inp: break
        s = inp[-1]
        for e in inp:
            e_in = cross(a, b, e) >= -1e-9
            s_in = cross(a, b, s) >= -1e-9
            if e_in:
                if not s_in:
                    den = (a[0]-b[0])*(s[1]-e[1]) - (a[1]-b[1])*(s[0]-e[0])
                    if abs(den) > 1e-12:
                        t = ((a[0]-s[0])*(s[1]-e[1]) - (a[1]-s[1])*(s[0]-e[0])) / den
                        poly.append((a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1])))
                poly.append(e)
            elif s_in:
                den = (a[0]-b[0])*(s[1]-e[1]) - (a[1]-b[1])*(s[0]-e[0])
                if abs(den) > 1e-12:
                    t = ((a[0]-s[0])*(s[1]-e[1]) - (a[1]-s[1])*(s[0]-e[0])) / den
                    poly.append((a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1])))
            s = e
    return area(poly)


def _preset_zfight_count(parts: list[dict], eps: float = 1e-3) -> int:
    all_faces = []
    for idx, pt in enumerate(parts):
        if pt.get("s", "Block") != "Block":
            continue
        p = pt.get("p"); sz = pt.get("sz")
        if not (isinstance(p, list) and isinstance(sz, list) and len(p) == 3 and len(sz) == 3):
            continue
        rot = pt.get("r") if isinstance(pt.get("r"), list) and len(pt.get("r")) == 3 else None
        for n, fc, pts in _block_faces(p, sz, rot):
            all_faces.append((idx, n, fc, pts))
    zf = 0
    for i in range(len(all_faces)):
        i1, n1, c1, pts1 = all_faces[i]
        for j in range(i + 1, len(all_faces)):
            i2, n2, c2, pts2 = all_faces[j]
            if i1 == i2:
                continue
            if (n1[0]*n2[0] + n1[1]*n2[1] + n1[2]*n2[2]) < 0.999:
                continue
            dist = abs((c2[0]-c1[0])*n1[0] + (c2[1]-c1[1])*n1[1] + (c2[2]-c1[2])*n1[2])
            if dist > eps:
                continue
            ax, ay, az = abs(n1[0]), abs(n1[1]), abs(n1[2])
            if az >= ax and az >= ay:
                q1 = [(q[0], q[1]) for q in pts1]; q2 = [(q[0], q[1]) for q in pts2]
            elif ay >= ax:
                q1 = [(q[0], q[2]) for q in pts1]; q2 = [(q[0], q[2]) for q in pts2]
            else:
                q1 = [(q[1], q[2]) for q in pts1]; q2 = [(q[1], q[2]) for q in pts2]
            if _poly2d_overlap(q1, q2) > 1e-4:
                zf += 1
    return zf


def run_eval(luau_path: Path) -> dict:
    src = luau_path.read_text(encoding="utf-8")
    try:
        packs = _eval_luau(src)
    except Exception as e:
        return {"benchmark": "tycoon_luau_blockpack", "candidate": str(luau_path), "score": 0.0, "error": f"Luau eval error: {e}"}

    if not isinstance(packs, list) or not packs:
        return {"benchmark": "tycoon_luau_blockpack", "candidate": str(luau_path), "score": 0.0, "error": "Module did not return a non-empty array of presets"}

    ids = set()
    tiers_seen = set()
    contract_ok = 0
    gameplay_ok = 0
    zfight_ok = 0
    polish_ok = 0
    errors = []

    for b in packs:
        if not isinstance(b, dict):
            errors.append("Non-table preset entry")
            continue
        bid = str(b.get("id", "?"))
        if bid in ids:
            errors.append(f"DUP_ID {bid}")
        ids.add(bid)
        tier = b.get("tier")
        if isinstance(tier, (int, float)) and 1 <= int(tier) <= 5:
            tiers_seen.add(int(tier))

        parts = b.get("parts", [])
        c_ok = isinstance(parts, list) and (18 <= len(parts) <= 95)
        if not c_ok:
            errors.append(f"{bid}: parts={len(parts) if isinstance(parts, list) else 0} not in [18,95]")

        cols = []
        mats = set()
        shapes = set()
        has_accent = False
        has_anchor = False

        for pi, pt in enumerate(parts if isinstance(parts, list) else []):
            m = pt.get("m")
            s = pt.get("s", "Block")
            p = pt.get("p")
            sz = pt.get("sz")
            if m not in VALID_MATS or s not in VALID_SHAPES or not (isinstance(p, list) and len(p) == 3 and isinstance(sz, list) and len(sz) == 3):
                c_ok = False
                errors.append(f"{bid} #{pi+1}: invalid part schema/mat/shape")
                continue
            vals = [float(v) for v in p + sz]
            if not all(math.isfinite(v) for v in vals) or any(v <= 0 for v in vals[3:]):
                c_ok = False
                errors.append(f"{bid} #{pi+1}: non-positive or non-finite sz/p")
                continue
            px, py, pz, sx, sy, sz_ = vals
            if abs(px) > 40 or abs(pz) > 40 or py < -18 or py > 56:
                c_ok = False
                errors.append(f"{bid} #{pi+1}: out of bounds")
            mats.add(m)
            shapes.add(s)
            if m in ("lantern", "accent"):
                has_accent = True
            if m == "anchor":
                has_anchor = True
            if pt.get("c") is not False and m not in NON_COLLIDABLE_MATS:
                cols.append((px-sx*0.5, py-sy*0.5, pz-sz_*0.5, px+sx*0.5, py+sy*0.5, pz+sz_*0.5, m))

        if c_ok:
            contract_ok += 1

        def has_ground(gx, gy, gz, tol):
            for c0, c1, c2, c3, c4, c5, _ in cols:
                if c0 - 1.2 <= gx <= c3 + 1.2 and c2 - 1.2 <= gz <= c5 + 1.2 and abs(c4 - gy) <= tol:
                    return True
            return False

        def is_blocked(qx, qz):
            for c0, c1, c2, c3, c4, c5, cm in cols:
                if cm != "anchor" and c4 > 1.2 and c1 < 10.0:
                    if c0 + 0.4 <= qx <= c3 - 0.4 and c2 + 0.4 <= qz <= c5 - 0.4:
                        return True
            return False

        g_ok = True
        for pname, px, pz in PORTS:
            if not has_ground(px, 0.0, pz, 1.8):
                g_ok = False
                errors.append(f"{bid}: missing ground at port {pname}")
            if is_blocked(px, pz):
                g_ok = False
                errors.append(f"{bid}: wall blocks port {pname}")

        sockets = b.get("sockets", [])
        if not isinstance(sockets, list) or len(sockets) < 2:
            g_ok = False
            errors.append(f"{bid}: needs >=2 sockets")
        else:
            for si, sk in enumerate(sockets):
                if not has_ground(sk[0], sk[1] - 0.2, sk[2], 1.8):
                    g_ok = False
                    errors.append(f"{bid}: socket #{si+1} floating")

        landing = b.get("landing")
        if not (isinstance(landing, list) and len(landing) == 3 and has_ground(landing[0], landing[1] - 1.0, landing[2], 2.2)):
            g_ok = False
            errors.append(f"{bid}: landing missing or floating")

        if g_ok:
            gameplay_ok += 1

        zf = _preset_zfight_count(parts if isinstance(parts, list) else [])
        if zf == 0:
            zfight_ok += 1
        else:
            errors.append(f"{bid}: {zf} coplanar Block Z-fight pair(s)")

        p_ok = (len(mats) >= 4 and len(shapes) >= 2 and has_accent and (int(tier or 0) < 4 or has_anchor))
        if p_ok:
            polish_ok += 1
        else:
            errors.append(f"{bid}: polish gap (mats={len(mats)}, shapes={len(shapes)}, accent={has_accent}, anchor={has_anchor})")

    n = len(packs)
    s_cov = (1.0 if len(ids) >= 8 else len(ids) / 8.0) + (1.0 if tiers_seen == {1, 2, 3, 4, 5} else len(tiers_seen) / 5.0)
    s_con = 2.0 * (contract_ok / n)
    s_gp = 2.0 * (gameplay_ok / n)
    s_zf = 2.0 * (zfight_ok / n)
    s_pol = 2.0 * (polish_ok / n)
    score = round(s_cov + s_con + s_gp + s_zf + s_pol, 3)

    return {
        "benchmark": "tycoon_luau_blockpack",
        "candidate": str(luau_path),
        "score": score,
        "presets": n,
        "unique_ids": len(ids),
        "tiers_covered": sorted(tiers_seen),
        "contract_passed": f"{contract_ok}/{n}",
        "gameplay_passed": f"{gameplay_ok}/{n}",
        "zfight_clean": f"{zfight_ok}/{n}",
        "polish_passed": f"{polish_ok}/{n}",
        "sample_errors": errors[:20],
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
        print(f"[tycoon_luau_blockpack] score={res['score']}/10.0  presets={res.get('presets')}  tiers={res.get('tiers_covered')}  contract={res.get('contract_passed')}  gameplay={res.get('gameplay_passed')}  zf_clean={res.get('zfight_clean')}  polish={res.get('polish_passed')}")
        for e in res.get("sample_errors", [])[:8]:
            print("  -", e)
    sys.exit(0 if res.get("score", 0) >= 9.5 else 1)


if __name__ == "__main__":
    main()
