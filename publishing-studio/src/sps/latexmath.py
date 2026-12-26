"""A small LaTeX-math front end: tokenizer, recursive-descent parser, randomized evaluator, SymPy source.

Scope is deliberately limited (elementwise algebra, sums, products, logs, fractions, indexed symbols,
simple function definitions, partial derivatives). Anything outside raises Unsupported, and callers must
report such input as *not checked*, never as passed.
"""
from __future__ import annotations
import math, random, re
from dataclasses import dataclass


class Unsupported(Exception):
    pass


TOKEN = re.compile(r"\\[a-zA-Z]+\*?|\\.|\d+\.\d+|\d+|[A-Za-z]|[^\s]")
STYLE = {r"\mathbf", r"\boldsymbol", r"\bm", r"\mathrm", r"\operatorname", r"\operatorname*", r"\mathit", r"\mathsf", r"\textrm"}
ACCENT = {r"\hat", r"\bar", r"\tilde", r"\overline", r"\widehat", r"\widetilde"}
GREEK = set("alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi pi rho sigma tau phi varphi chi psi omega "
            "Gamma Delta Theta Lambda Xi Pi Sigma Phi Psi Omega".split())
FUNCS = {"log", "ln", "exp", "sqrt", "tanh", "sin", "cos", "max", "min"}
SPACING = {r"\,", r"\;", r"\:", r"\!", r"\ ", r"\quad", r"\qquad", r"\left", r"\right", r"\big", r"\Big", r"\bigl", r"\bigr",
           r"\displaystyle", r"\nonumber", r"\limits", r"\biggl", r"\biggr", r"\Bigl", r"\Bigr"}
RELS = {"=", r"\ge", r"\geq", r"\le", r"\leq", r"\approx", "<", ">", r"\equiv", r"\propto", r"\sim", r"\to", r"\neq", r"\in"}


def clean(tex: str) -> str:
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    tex = re.sub(r"\\(?:text|mbox|textbf)\{[^{}]*\}", lambda m: " " if re.search(r"[\u3040-\u9fff]", m.group(0)) else r"\mathrm{" + re.sub(r"\W", "", m.group(0)[m.group(0).index("{"):]) + "}", tex)
    tex = re.sub(r"\\(?:begin|end)\{(?:aligned|align\*?|split|gathered|equation\*?|array|eqnarray\*?)\}(?:\{[^}]*\})?", " ", tex)
    return tex.replace(r"\vert", "|").replace(r"\mid", "|").replace(r"\lvert", "|").replace(r"\rvert", "|")


def tokens(tex: str) -> list[str]:
    out = [t for t in TOKEN.findall(clean(tex)) if t not in SPACING]
    return [t for t in out if t not in ("&",)]


def balanced(tex: str) -> str | None:
    """Return a message when delimiters or environments do not match."""
    stack = []
    for t in TOKEN.findall(re.sub(r"\\text\{[^{}]*\}", "", tex)):
        if t == "{": stack.append(t)
        elif t == "}":
            if not stack: return "unmatched }"
            stack.pop()
    if stack: return "unmatched {"
    b, e = re.findall(r"\\begin\{([^}]+)\}", tex), re.findall(r"\\end\{([^}]+)\}", tex)
    if sorted(b) != sorted(e): return f"environment mismatch: begin {b}, end {e}"
    l, r = len(re.findall(r"\\left(?![a-zA-Z])", tex)), len(re.findall(r"\\right(?![a-zA-Z])", tex))
    if l != r: return f"\\left/\\right mismatch: {l} vs {r}"


# ------------------------------------------------------------------ parser

@dataclass(frozen=True)
class N:                      # expression node
    op: str
    a: tuple = ()

    def __str__(self): return f"{self.op}({', '.join(map(str, self.a))})"


def sym(name, idx=()): return N("sym", (name, tuple(idx)))


class Parser:
    """expr := term (+|- term)*; term := factor factor*; the usual textbook conventions apply:
    a function without parentheses takes the following product; \\sum extends to the next + or -."""

    def __init__(self, toks): self.t, self.i = toks, 0
    def peek(self, k=0): return self.t[self.i + k] if self.i + k < len(self.t) else None
    def next(self): self.i += 1; return self.t[self.i - 1]

    def expect(self, x):
        if self.peek() != x: raise Unsupported(f"expected {x!r}, found {self.peek()!r}")
        self.next()

    def group_tokens(self):
        """Tokens of one argument: {...} or a single token."""
        if self.peek() is None: raise Unsupported("missing argument")
        if self.peek() != "{": return [self.next()]
        self.next(); d, out = 1, []
        while True:
            if self.peek() is None: raise Unsupported("unbalanced braces")
            t = self.next()
            if t == "{": d += 1
            if t == "}":
                d -= 1
                if d == 0: return out
            out.append(t)

    def sub(self, toks):
        p = Parser(toks); e = p.expr()
        if p.peek() is not None: raise Unsupported(f"trailing {p.peek()!r}")
        return e

    def expr(self):
        neg = False
        while self.peek() in ("+", "-"): neg ^= self.next() == "-"
        e = self.term()
        if neg: e = N("neg", (e,))
        while self.peek() in ("+", "-"):
            o = self.next(); r = self.term()
            e = N("add", (e, r if o == "+" else N("neg", (r,))))
        return e

    STOP = {")", "]", "}", "+", "-", ",", ";", "|", ".", ":", "。", "，", None} | RELS

    def term(self):
        e = self.factor()
        while True:
            t = self.peek()
            if t in (r"\cdot", r"\times", "*", r"\odot"): self.next(); e = N("mul", (e, self.factor()))
            elif t == "/": self.next(); e = N("div", (e, self.factor()))
            elif t in self.STOP or t == r"\}": return e
            else: e = N("mul", (e, self.factor()))

    def factor(self):
        if self.peek() == "-": self.next(); return N("neg", (self.factor(),))
        b = self.atom()
        return self.power(b)

    def power(self, b):
        if self.peek() == "^":
            self.next(); g = self.group_tokens()
            if g in ([r"\top"], ["T"]) : return N("T", (b,))
            return self.power(N("pow", (b, self.sub(g))))
        return b

    def index(self):
        """subscripts and parenthesised superscripts such as x^{(i)}_j -> index tuple"""
        idx = []
        while True:
            if self.peek() == "_":
                self.next(); g = self.group_tokens()
                parts, cur = [], []
                for t in g:
                    if t == ",": parts.append(cur); cur = []
                    else: cur.append(t)
                parts.append(cur)
                for p in parts:
                    if len(p) == 2 and all(re.fullmatch(r"\d", x) for x in p): idx += [N("num", (x,)) for x in p]
                    elif len(p) > 1 and all(re.fullmatch(r"[A-Za-z]", x) for x in p): idx += [sym(x) for x in p]      # g_{ijk} has three indices
                    else: idx.append(self.sub(p))
            elif self.peek() == "^" and self.t[self.i + 1:self.i + 3] == ["{", "("]:
                self.next(); g = self.group_tokens(); idx.append(self.sub(g[1:-1]))
            else: return idx

    def args(self, close):
        out = [self.expr()]
        while self.peek() in (",", ";", "|"): self.next(); out.append(self.expr())
        self.expect(close); return out

    def bounds(self):
        var = lo = hi = None
        for _ in range(2):
            if self.peek() == "_":
                self.next(); g = self.group_tokens()
                if "=" in g:
                    k = g.index("="); var, lo = "".join(g[:k]), self.sub(g[k + 1:])
                else: var = "".join(g)
            elif self.peek() == "^": self.next(); hi = self.sub(self.group_tokens())
        if not var: raise Unsupported("sum without an index")
        return var, lo, hi

    def name(self, t):
        if t in STYLE: return "".join(self.group_tokens()).replace("\\", "")
        if t in ACCENT: 
            g = self.group_tokens()
            inner = "".join(x.lstrip("\\") for x in g if x not in STYLE and x not in "{}")
            return t[1:].replace("overline", "bar").replace("wide", "") + "_" + inner
        return t.lstrip("\\")

    def atom(self):
        t = self.next() if self.peek() is not None else None
        if t is None: raise Unsupported("unexpected end")
        if t == "{" : 
            self.i -= 1; return self.sub(self.group_tokens())
        if t in ("(", "[", r"\{"):
            c = {"(": ")", "[": "]", r"\{": r"\}"}[t]; e = self.expr(); self.expect(c); return e
        if re.fullmatch(r"[\d.]+", t): return N("num", (t,))
        if t in (r"\frac", r"\dfrac", r"\tfrac"): return N("div", (self.sub(self.group_tokens()), self.sub(self.group_tokens())))
        if t == r"\sqrt": return N("fn", ("sqrt", (self.sub(self.group_tokens()),)))
        if t in (r"\sum", r"\prod"):
            v, lo, hi = self.bounds()
            sign = 1
            while self.peek() == "-": self.next(); sign = -sign
            body = self.term()
            if sign < 0: body = N("neg", (body,))
            return N("sum" if t == r"\sum" else "prod", (v, lo, hi, body))
        if t in (r"\operatorname*", r"\operatorname") and self.t[self.i:self.i + 1] == ["{"] and "".join(self.t[self.i + 1:self.i + 7]) in ("argmax", "argmin"):
            nm = self.name(t); idx = self.index(); return N(nm, (idx[0].a[0], self.term()))
        if t in (r"\partial", r"\nabla") and self.peek() == "_":
            idx = self.index(); f = self.factor(); return N("partial", (idx[0], f))
        if t.lstrip("\\") in FUNCS and t.startswith("\\"):
            f = t[1:]
            if self.peek() in ("(", "["):
                c = {"(": ")", "[": "]"}[self.next()]; a = self.args(c)
                return N("fn", (f, tuple(a)))
            if self.peek() == "{": return N("fn", (f, (self.sub(self.group_tokens()),)))
            # textbook convention: \log extends over the following product
            return N("fn", (f, (self.fn_operand(),)))
        if t in (r"\infty",): raise Unsupported(t)
        if re.fullmatch(r"[A-Za-z]", t) or t in STYLE or t in ACCENT or t[1:] in GREEK:
            nm = self.name(t); idx = self.index()
            if self.peek() in ("(", "[") and (len(nm) > 1 and "_" not in nm and nm not in GREEK or nm in ("P", "p", "q", "l", "D", "G", "H", "L", "f", "g")):
                c = {"(": ")", "[": "]"}[self.next()]; a = self.args(c)
                return N("call", (nm, tuple(a), tuple(self.index())))
            return sym(nm, idx)
        raise Unsupported(f"token {t}")

    def fn_operand(self):
        e = self.factor()
        while self.peek() not in self.STOP and self.peek() not in (r"\}",) and not (self.peek() or "").startswith(r"\log"):
            if self.peek() == "/": self.next(); e = N("div", (e, self.factor()))
            else: e = N("mul", (e, self.factor()))
        return e


def parse_expr(tex: str) -> N:
    p = Parser(tokens(tex)); e = p.expr()
    while p.peek() in (".", ",", "。", "，", ";"): p.next()
    if p.peek() is not None: raise Unsupported(f"trailing {p.peek()!r}")
    return e


def split_relations(tex: str) -> list[list[tuple[str, str]]]:
    """Split into rows, each a list of (relation, expression TeX); alignment rows that begin with a
    relation continue the previous row."""
    body = clean(tex)
    rows, out = re.split(r"\\\\(?:\[[^\]]*\])?", body), []
    for row in rows:
        toks = [t for t in re.findall(r"\\[a-zA-Z]+\*?|\\.|\s+|.", row, re.S)]
        depth, cur, rel, chain = 0, "", "", []
        for t in toks:
            if t in "([{" or t in (r"\{", ): depth += 1
            elif t in ")]}" or t in (r"\}", ): depth -= 1
            if depth == 0 and t in RELS and t not in (r"\in", r"\sim", r"\to"):
                chain.append((rel, cur)); rel, cur = t, ""
            elif t != "&": cur += t
        chain.append((rel, cur))
        if out and not chain[0][1].strip() and len(chain) > 1: out[-1] += chain[1:]
        elif any(x.strip() for _, x in chain): out.append(chain)
    return out


# ------------------------------------------------------------------ randomized evaluation

class Env:
    """Random but consistent assignment: the same symbol with the same index always has one value."""

    def __init__(self, seed=0, size=3, simplex=(), positive=(), defs=None):
        self.r = random.Random(seed); self.size = size; self.vals = {}; self.b = {}; self.used = set()
        self.simplex, self.positive, self.defs, self.depth = set(simplex), set(positive), defs or {}, 0

    def value(self, name, idx):
        k = (name, idx); self.used.add(name)
        if k not in self.vals:
            if name in self.simplex and idx:
                w = [self.r.random() + .05 for _ in range(self.size)]; s = sum(w)
                for i in range(self.size): self.vals[(name, idx[:-1] + (i + 1,))] = w[i] / s
                self.vals.setdefault(k, w[0] / s)
            else:
                self.vals[k] = self.r.uniform(.15, .95) if name in self.positive else self.r.uniform(-1.5, 1.5)
        return self.vals[k]


def ev(n: N, e: Env) -> float:
    o, a = n.op, n.a
    if o == "num": return float(a[0])
    if o == "neg": return -ev(a[0], e)
    if o == "add": return ev(a[0], e) + ev(a[1], e)
    if o == "mul": return ev(a[0], e) * ev(a[1], e)
    if o == "div": return ev(a[0], e) / ev(a[1], e)
    if o == "pow": return ev(a[0], e) ** ev(a[1], e)
    if o == "fn":
        x = [ev(z, e) for z in a[1]]
        return {"log": math.log, "ln": math.log, "exp": math.exp, "sqrt": math.sqrt, "tanh": math.tanh, "sin": math.sin,
                "cos": math.cos, "max": lambda *v: max(v), "min": lambda *v: min(v)}[a[0]](*x)
    if o in ("sum", "prod"):
        v, lo, hi, body = a
        start = int(ev(lo, e)) if lo else 1
        end = e.size if hi is None or (hi.op == "sym" and hi.a[0] not in e.b) else int(ev(hi, e))
        old, tot = e.b.get(v), 0.0 if o == "sum" else 1.0
        for k in range(start, end + 1):
            e.b[v] = k; x = ev(body, e); tot = tot + x if o == "sum" else tot * x
        if old is None: e.b.pop(v, None)
        else: e.b[v] = old
        return tot
    if o in ("argmax", "argmin"):
        old, v = e.b.get(a[0]), {}
        for k in range(1, e.size + 1): e.b[a[0]] = k; v[k] = ev(a[1], e)
        if old is None: e.b.pop(a[0])
        else: e.b[a[0]] = old
        return float((max if o == "argmax" else min)(v, key=v.get))
    if o == "partial":
        t = a[0]
        if t.op != "sym": raise Unsupported("derivative variable")
        key = (t.a[0], tuple(index_value(i, e) for i in t.a[1])); e.value(*key); x0, h = e.vals[key], 1e-5
        e.vals[key] = x0 + h; up = ev(a[1], e); e.vals[key] = x0 - h; dn = ev(a[1], e); e.vals[key] = x0
        return (up - dn) / (2 * h)
    if o == "sym":
        nm, ix = a
        if nm in e.b and not ix: return float(e.b[nm])
        if nm == "e" and not ix: return math.e
        if nm == "pi": return math.pi
        idx = tuple(index_value(i, e) for i in ix)
        d = e.defs.get((nm, len(idx)))
        if d: return expand(d, idx, e)
        if not ix and (nm, 1) in e.defs: raise Unsupported(f"vector {nm} used as a scalar")
        return e.value(nm, idx)
    if o == "call":
        nm, args, ix = a
        idx = tuple(index_value(i, e) for i in ix)
        if nm == "softmax" and len(idx) == 1 and args[0].op == "sym":
            v = [ev(sym(args[0].a[0], (N("num", (str(k),)),)), e) for k in range(1, e.size + 1)]
            m = [math.exp(x) for x in v]; return m[idx[0] - 1] / sum(m)
        d = e.defs.get((nm, "call"))
        if d:
            if d[0] != tuple(str(x) for x in args): raise Unsupported(f"{nm} applied to arguments other than those it was defined with")
            return expand(((), d[1]), (), e)
        d = e.defs.get((nm, "call", canon(n, e)))
        if d: return expand(d, (), e)
        k = (nm, canon(n, e))
        if nm in ("P", "p", "q"): e.positive.add(nm)
        return e.value(*k)
    raise Unsupported(o)


def index_value(i, e):
    v = ev(i, e) if i.op != "sym" or i.a[0] in e.b or i.a[1] else e.b.setdefault(i.a[0], 1 + e.r.randrange(e.size))
    return int(round(v))


def canon(n, e):
    """Identity of an opaque call, with bound indices substituted by their values."""
    def c(x):
        if isinstance(x, N):
            if x.op == "sym": return (x.a[0], tuple(e.b.get(i.a[0], i.a[0]) if isinstance(i, N) and i.op == "sym" else str(i) for i in x.a[1]))
            return (x.op, tuple(c(y) for y in x.a))
        if isinstance(x, tuple): return tuple(c(y) for y in x)
        return x
    return (c(n.a[1]),)


def expand(d, idx, e):
    params, body = d
    if e.depth > 12: raise Unsupported("recursive definition")
    save = {p: e.b.get(p) for p in params}
    for p, v in zip(params, idx): e.b[p] = v
    e.depth += 1
    try: return ev(body, e)
    finally:
        e.depth -= 1
        for p, v in save.items():
            if v is None: e.b.pop(p, None)
            else: e.b[p] = v


def symbols(n, out=None):
    """All (name, arity) pairs in an expression."""
    out = set() if out is None else out
    if isinstance(n, N):
        if n.op == "sym":
            out.add((n.a[0], len(n.a[1])))
        for x in n.a: symbols(x, out)
    elif isinstance(n, tuple):
        for x in n: symbols(x, out)
    return out


def free_indices(n, bound=frozenset()):
    """Single-letter index symbols that are free in the expression."""
    out = set()
    if isinstance(n, N):
        if n.op in ("sum", "prod"):
            v, lo, hi, body = n.a
            out |= free_indices(body, bound | {v})
            for x in (lo, hi):
                if x: out |= free_indices(x, bound) | ({x.a[0]} if x.op == "sym" else set())
            return out
        if n.op == "sym":
            for i in n.a[1]:
                for nm, _ in symbols(i): 
                    if nm not in bound: out.add(nm)
            if len(n.a[0]) == 1 and not n.a[1] and n.a[0] not in bound: out.add(n.a[0])
            return out
        for x in n.a: out |= free_indices(x, bound)
    elif isinstance(n, tuple):
        for x in n: out |= free_indices(x, bound)
    return out


def definition_of(lhs: N, rhs: N):
    """Turn `x_j = expr`, `l(y, yhat) = expr` or `P(Y|X) = expr` into a lookup entry."""
    if lhs.op == "sym" and lhs.a[1] and all(i.op == "sym" and not i.a[1] for i in lhs.a[1]):
        return (lhs.a[0], len(lhs.a[1])), (tuple(i.a[0] for i in lhs.a[1]), rhs)
    if lhs.op == "sym" and lhs.a[1] and all(i.op == "num" for i in lhs.a[1]): return (lhs.a[0], "at", str(lhs.a[1])), ((), rhs)
    if lhs.op == "sym" and not lhs.a[1]: return (lhs.a[0], 0), ((), rhs)
    if lhs.op == "call" and not lhs.a[2]:
        if lhs.a[0] in ("P", "p", "q"): return (lhs.a[0], "call", canon(lhs, Env())), ((), rhs)
        return (lhs.a[0], "call"), (tuple(str(x) for x in lhs.a[1]), rhs)
    return None


def to_sympy(n: N) -> str:
    """Scalar expression -> Python/SymPy source; an indexed symbol x_t becomes x(t)."""
    o, a = n.op, n.a
    if o == "num": return f"Rational('{a[0]}')" if "." in a[0] else f"Integer({a[0]})"
    if o == "neg": return f"(-{to_sympy(a[0])})"
    if o == "pow": return f"({to_sympy(a[0])}**{to_sympy(a[1])})"
    if o in ("add", "mul", "div"): return f"({to_sympy(a[0])}{dict(add='+', mul='*', div='/')[o]}{to_sympy(a[1])})"
    if o == "fn": return f"{a[0].replace('ln', 'log')}({', '.join(map(to_sympy, a[1]))})"
    if o == "sym": return a[0] + (f"({', '.join(to_sympy(i) for i in a[1])})" if a[1] else "")
    if o == "prod":
        v, lo, hi, body = a
        return f"prod([{to_sympy(body)} for {v} in range(int({to_sympy(lo)}), int({to_sympy(hi)})+1)])"
    raise Unsupported(o)


def sizes(n, out=None):
    """Upper limits of sums and products (the n of sum_{i=1}^n): they are dimensions, not free reals."""
    out = set() if out is None else out
    if isinstance(n, N):
        if n.op in ("sum", "prod") and n.a[2] is not None and n.a[2].op == "sym" and not n.a[2].a[1]: out.add(n.a[2].a[0])
        for x in n.a: sizes(x, out)
    elif isinstance(n, tuple):
        for x in n: sizes(x, out)
    return out


def symbols_names(n): return {s for s, _ in symbols(n)}
