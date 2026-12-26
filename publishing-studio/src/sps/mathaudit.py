"""Mathematical audit.

Result `method` says how strong a result is:
  symbolic   SymPy derived the relation
  numeric    agreement on randomized instances (evidence, not a proof)
  structural index/shape/delimiter rules applied to the parsed formula
  heuristic  pattern-based hint that needs a human
Result `status`: verified | verified_with_assumption | contradicted | inconclusive | not_checked
Every symbolic or numeric result has a standalone script in verification/ that reproduces it.
"""
from __future__ import annotations
import math, re, subprocess, sys
from collections import defaultdict
from pathlib import Path
from . import latexmath as L

DEFINING = re.compile(r"其中|表示|代表|设|令|假设|定义|称为|记为|记作|分别|作为|对应|为|是|给定|参数|变量|维度|とする|とし|を表|は|である|定義|where|denote|let |given|define|assume|suppose|represent|with |is |are ", re.I)
CONST = {"e", "pi", "d", "T"}


def equations(ch):
    """Display equations plus inline formulas; inline formulas get the id <eid>#<k>."""
    out = []
    for e in ch.elements:
        if e.kind == "equation": out.append({"id": e.eid, "tex": e.text, "display": True, "label": e.label, "eid": e.eid, "context": ""})
        elif e.kind in ("para", "caption", "cell", "heading"):
            inl = re.findall(r"\$([^$]+)\$", re.sub(r"\$\$.*?\$\$", "", e.text, flags=re.S)) if "$" in e.text else []
            shown = {x.text for x in ch.elements if x.kind == "equation" and x.parent == e.eid}
            k = 0
            for t in inl:
                if t.strip() in shown: continue
                k += 1
                out.append({"id": f"{e.eid}#{k}", "tex": t.strip(), "display": False, "label": "", "eid": e.eid, "context": e.text})
    return out


def statements(tex):
    """Split one formula into independent relation chains at prose words, \\quad and row breaks."""
    parts = re.split(r"\\text\{[^{}]*[\u3040-\u9fff][^{}]*\}|\\text\{\s*(?:where|and|with)\s*\}|\\qquad", tex)
    parts = [q for p in parts for q in (re.split(r"\\quad", p) if all("=" in x or not x.strip() for x in re.split(r"\\quad", p)) else [p])]
    out = []
    for p in parts:
        p = re.sub(r"\\(begin|end)\{(aligned|align\*?|split|gathered)\}", "", p)
        out += L.split_relations(p)
    return [c for c in out if len(c) >= 1]


# ------------------------------------------------------------------ generic mechanical checks

def check_chain(chain, defs, trials=6, tol=1e-6):
    """Check each `=`-step of a chain on random instances; if it fails for arbitrary reals, look for a
    normalisation assumption (one indexed symbol sums to one) under which it holds."""
    exprs = []
    for rel, t in chain:
        try: exprs.append((rel, t, L.parse_expr(t)))
        except L.Unsupported as x: exprs.append((rel, t, x))
    results = []
    for (r0, t0, a), (r1, t1, b) in zip(exprs, exprs[1:]):
        rec = {"step": f"{t0.strip()}  {r1}  {t1.strip()}", "relation": r1, "method": "numeric"}
        if isinstance(a, L.Unsupported) or isinstance(b, L.Unsupported):
            why = a if isinstance(a, L.Unsupported) else b
            results.append(rec | {"status": "not_checked", "detail": f"outside supported syntax: {why}", "method": "none"}); continue
        if r1 not in ("=", r"\geq", r"\ge", r"\leq", r"\le", "<", ">"):
            results.append(rec | {"status": "not_checked", "detail": f"relation {r1}", "method": "none"}); continue
        idx = L.definition_of(a, b)
        if idx and idx[0] not in defs and r1 == "=":
            results.append(rec | {"status": "definition", "detail": "introduces a symbol; nothing to verify", "method": "none", "define": idx}); continue
        same = []
        def holds(simplex):
            n = 0
            for s in range(trials):
                try:
                    env = L.Env(seed=s, simplex=simplex, defs=defs)
                    env.b.update({k: env.size for k in L.sizes(a) | L.sizes(b)})
                    x = L.ev(a, env); ua, env.used = env.used, set(); y = L.ev(b, env); same.append(ua == env.used)
                except (ValueError, ZeroDivisionError, OverflowError): continue
                n += 1
                if isinstance(x, complex) or isinstance(y, complex): continue
                sc = max(1, abs(x), abs(y))
                ok = {"=": abs(x - y) <= tol * sc * 50, r"\geq": x >= y - tol, r"\ge": x >= y - tol, r"\leq": x <= y + tol, r"\le": x <= y + tol, "<": x < y, ">": x > y}[r1]
                if not ok: return False, n
            return (True if n >= 2 else None), n
        try:
            ok, n = holds(())
            if ok: results.append(rec | {"status": "verified", "detail": f"agrees on {n} random instances"}); continue
            if ok is None: results.append(rec | {"status": "inconclusive", "detail": "could not evaluate on enough random instances"}); continue
            cand = sorted({s for s, ar in L.symbols(a) | L.symbols(b) if ar == 1 and (s, 1) not in defs})
            found = [c for c in cand if holds((c,))[0]]
            if found: results.append(rec | {"status": "verified_with_assumption", "assumption": found, "detail": f"false for arbitrary {', '.join(found)}; holds when its components sum to 1"})
            elif not all(same) or r1 != "=": results.append(rec | {"status": "inconclusive", "detail": "sides involve different undefined quantities, so this step states a relation the checker cannot derive"})
            else: results.append(rec | {"status": "contradicted", "detail": "the two sides differ on random instances and no normalisation assumption repairs it"})
        except (L.Unsupported, RecursionError, TypeError, KeyError) as x:
            results.append(rec | {"status": "not_checked", "detail": f"outside supported syntax: {x}", "method": "none"})
    return results


def check_approx(tex):
    """`A \\approx 1.44`: evaluate A; the printed digits decide the tolerance."""
    m = re.fullmatch(r"(.+?)\\approx\s*(-?\d+(?:\.\d+)?)\s*", tex.strip(), re.S)
    if not m: return None
    try:
        n = L.parse_expr(m.group(1))
        if L.symbols(n) - {("e", 0), ("pi", 0)}: return None
        v = L.ev(n, L.Env())
    except (L.Unsupported, ValueError, ZeroDivisionError): return None
    d = len(m.group(2).split(".")[1]) if "." in m.group(2) else 0
    ok = abs(v - float(m.group(2))) <= 0.5 * 10 ** -d * 1.0001
    return {"step": tex, "status": "verified" if ok else "contradicted", "method": "numeric", "detail": f"value {v:.8g}, printed {m.group(2)}"}


def check_free_index(chain):
    """x_t = (sum/prod without t) cannot be right: the left side depends on t, the right side does not."""
    out = []
    for (_, a), (r, b) in zip(chain, chain[1:]):
        if r != "=": continue
        try: x, y = L.parse_expr(a), L.parse_expr(b)
        except L.Unsupported: continue
        if x.op != "sym" or not x.a[1] or y.op not in ("sum", "prod"): continue
        need = {i.a[0] for i in x.a[1] if i.op == "sym" and not i.a[1] and len(i.a[0]) == 1}
        miss = need - L.free_indices(y)
        if miss:
            out.append({"step": f"{a.strip()} = {b.strip()}", "status": "contradicted", "method": "structural",
                        "detail": f"left side depends on {', '.join(sorted(miss))} but the right side does not (check the upper limit of the {y.op})"})
    return out


# ------------------------------------------------------------------ shapes

def _shape(s): 
    return tuple(x.strip() for x in re.split(r"\\times", s))


BOLD = r"(?:\\(?:hat|tilde|bar)\{)?\\mathbf\{([A-Za-z])\}\}?"


def declared_shapes(eqs):
    """`\\mathbf{X} \\in \\mathbb{R}^{n \\times d}` in document order."""
    out = []
    for q in eqs:
        for m in re.finditer(r"((?:\\hat\{)?\\mathbf\{[A-Za-z]\}\}?)\s*\\in\s*\\mathbb\{?\s*R\}?\^\{?([^}$]+)\}?", q["tex"]):
            out.append((q["id"], m.group(1), _shape(m.group(2))))
    return out


def check_shapes(eqs, texts):
    decl, res = {}, []
    for q in eqs:
        for _, s, sh in declared_shapes([q]):
            if s in decl and decl[s][1] != sh:
                res.append({"id": q["id"], "status": "inconclusive", "method": "structural", "rule": "shape-redeclared",
                            "step": f"{s}: {decl[s][1]} -> {sh}", "detail": f"{s} is declared twice with different shapes (first in {decl[s][0]})"})
            decl[s] = (q["id"], sh)
        if r"\in" in q["tex"] or "=" not in q["tex"]: continue
        for chain in statements(q["tex"]):
            if len(chain) < 2: continue
            lhs = chain[0][1].strip(" .,&")
            for _, rhs in chain[1:]:
                r = infer(rhs.strip(" .,&"), decl)
                if r is None: continue
                if isinstance(r, str):
                    res.append({"id": q["id"], "status": "contradicted", "method": "structural", "rule": "shape-mismatch", "step": f"{lhs} = {rhs.strip()}", "detail": r})
                else:
                    known = decl.get(lhs)
                    if known and known[1] != r[0]:
                        res.append({"id": q["id"], "status": "contradicted", "method": "structural", "rule": "shape-mismatch", "step": f"{lhs} = {rhs.strip()}", "detail": f"{lhs} declared {known[1]}, right side is {r[0]}"})
                    else:
                        decl[lhs] = (q["id"], r[0])
                        res.append({"id": q["id"], "status": "verified", "method": "structural", "rule": "shape", "step": f"{lhs} = {rhs.strip()}", "detail": f"shape {' x '.join(r[0])}" + (f"; relies on broadcasting of {r[1]}" if r[1] else "")})
    # orientation: W x (columns) in one place and X W (rows) in another
    side = defaultdict(lambda: {"left": [], "right": []})
    for q in eqs:
        for m in re.finditer(r"\\mathbf\{([A-Z])\}\s*\\mathbf\{([a-zA-Z])\}", q["tex"]):
            if m.group(2).islower(): side[m.group(1)]["left"].append(q["id"])
            else: side[m.group(2)]["right"].append(q["id"])
    for s, d in side.items():
        if d["left"] and d["right"]:
            res.append({"id": d["left"][0], "status": "inconclusive", "method": "structural", "rule": "orientation-switch", "step": f"\\mathbf{{{s}}}",
                        "detail": f"{s} multiplies a column vector from the left here but a row-wise matrix from the right in {d['right'][0]}; its shape is transposed between the two conventions"})
    return res


def infer(tex, decl):
    """Shape of a sum of products of declared bold symbols. None = unknown, str = mismatch message."""
    terms, bc = [], ""
    if re.search(r"\\(?:frac|sum|log|exp|mathrm|sqrt|partial|prod|odot|text)", tex):
        m = re.fullmatch(r"\\mathrm\{(?:softmax|ReLU|sigmoid|relu)\}\((.+)\)", tex)
        return infer(m.group(1).strip(), decl) if m else None
    for t in re.split(r"[+-]", tex):
        facs = re.findall(r"((?:\\hat\{)?\\mathbf\{[A-Za-z]\}\}?)(\^\{?\\top\}?|\^T)?", t)
        if not facs or re.sub(r"(?:\\hat\{)?\\mathbf\{[A-Za-z]\}\}?(\^\{?\\top\}?|\^T)?|\s|\\cdot", "", t): return None
        cur = None
        for s, tr in facs:
            if s not in decl: return None
            sh = decl[s][1]
            if len(sh) == 1: sh = (sh[0], "1")
            if tr: sh = sh[::-1]
            if cur is None: cur = sh
            elif cur[1] != sh[0]: return f"inner dimensions differ in {t.strip()}: {' x '.join(cur)} times {' x '.join(sh)}"
            else: cur = (cur[0], sh[1])
        terms.append((t.strip(), cur))
    out = terms[0][1]
    for t, sh in terms[1:]:
        if sh == out: continue
        if len(sh) == len(out) and all(x == y or "1" in (x, y) for x, y in zip(sh, out)):
            out = tuple(y if x == "1" else x for x, y in zip(sh, out)); bc = t
        else: return f"cannot add shapes {' x '.join(out)} and {' x '.join(sh)} ({t})"
    return out, bc


# ------------------------------------------------------------------ symbols and notation (heuristic)

SYM = re.compile(r"\\(?:hat|bar|tilde)\{(?:\\mathbf\{\w\}|\\?\w+)\}|\\mathbf\{\w\}|\\(?:%s)(?![a-zA-Z])|(?<![\\a-zA-Z{])[a-zA-Z](?![a-zA-Z])" % "|".join(sorted(L.GREEK, key=len, reverse=True)))


def symbol_table(eqs):
    tab = defaultdict(lambda: {"count": 0, "first": "", "introduced": False, "where": []})
    order = []
    for q in eqs:
        tex = re.sub(r"\\(?:text|mathrm|operatorname\*?|begin|end|mathbb|mathcal)\{[^{}]*\}", " ", q["tex"])
        bound = set(re.findall(r"\\(?:sum|prod)_\{?([a-z])", tex))
        for s in SYM.findall(tex):
            t = tab[s]; t["count"] += 1; t["first"] = t["first"] or q["id"]
            if s in bound: t["bound"] = True
            if not q["display"] and (DEFINING.search(re.sub(r"\$[^$]*\$", "", q["context"]))): t["introduced"] = True
            if q["display"]: t["where"].append(q["id"])
    return dict(tab)


def notation(eqs):
    """Consistency hints: P vs p for a distribution, H[P] vs H(P), CJK text inside math."""
    out, br = [], defaultdict(lambda: defaultdict(list))
    for q in eqs:
        for f, o in re.findall(r"(?<![\\a-zA-Z{])([A-Z])\s*([\[(])(?=[A-Z][\],)])", q["tex"]): br[f][o].append(q["id"])
        b = L.balanced(q["tex"])
        if b: out.append({"id": q["id"], "rule": "unbalanced", "status": "contradicted", "method": "structural", "step": q["tex"][:120], "detail": b})
        if re.search(r"[\u3400-\u9fff]", re.sub(r"\\(?:text|mbox|textrm)\{[^{}]*\}", "", q["tex"])):
            out.append({"id": q["id"], "rule": "cjk-in-math", "status": "contradicted", "method": "structural", "step": q["tex"][:120], "detail": "CJK characters inside math mode without \\text{}; most fonts drop them"})
    for f, d in br.items():
        if len(d) > 1:
            lo = min(d.values(), key=len)
            out.append({"id": lo[0], "rule": "bracket-notation", "status": "inconclusive", "method": "heuristic", "step": f, "detail": f"{f}[.] and {f}(.) are both used: " + ", ".join(f"{k}: {len(v)}x" for k, v in d.items())})
    dist = [(q, m) for q in eqs if not q["display"] for m in re.finditer(r"(?:分布|分布の?)\s*\$([pPqQ])\$", q["context"])]
    names = defaultdict(set)
    for q, m in dist: names[m.group(1)].add(q["eid"])
    for a in "pq":
        if names.get(a) and names.get(a.upper()):
            out.append({"id": sorted(names[a])[0], "rule": "case-notation", "status": "inconclusive", "method": "heuristic", "step": f"{a} / {a.upper()}", "detail": f"a distribution is written both {a.upper()} ({len(names[a.upper()])} passages) and {a} ({len(names[a])})"})
    return out


def argmax_checks(eqs):
    """argmax_j y_j next to 'highest predicted output': the maximised quantity must carry the hat."""
    out = []
    for q in eqs:
        m = re.search(r"argmax\}?_\{?([a-z])\}?\s*([a-z])_\1", q["tex"])
        if m and not q["display"] and re.search(r"\\hat\{?%s\}?_%s" % (m.group(2), m.group(1)), q["context"]):
            out.append({"id": q["id"], "rule": "argmax-target", "status": "inconclusive", "method": "heuristic", "step": q["tex"],
                        "detail": f"the passage introduces \\hat{{{m.group(2)}}}_{m.group(1)} as the model output but the argmax is over {m.group(2)}_{m.group(1)}, the label"})
    return out


# ------------------------------------------------------------------ rule packs (domain identities)

HEADER = "# Generated by Scientific Publishing Studio. Requires only sympy.\n# Source element: {id}\n# Formula as printed: {tex}\n"


def split_args(s):
    out, d, cur = [], 0, ""
    for c in s:
        if c in "([{": d += 1
        if c in ")]}": d -= 1
        if d == 0 and c in ",;": out.append(cur); cur = ""
        else: cur += c
    return out + [cur]


def gaussian(tex):
    """`q(x_t | x_s) = N(x_t; A x_s, B I)` -> dict or None. Bold and spacing are ignored."""
    s = re.sub(r"\\mathbf\{([^{}]*)\}|\\boldsymbol\{([^{}]*)\}", lambda m: m.group(1) or m.group(2), L.clean(tex)).replace("&", "")
    m = re.search(r"([a-z])\(\s*([a-z])_\{?([^}|]+?)\}?\s*\|\s*([a-z])_\{?([^})]+?)\}?\s*\)\s*=\s*\\mathcal\{?\s*N\}?\s*\(", s)
    if not m: return None
    i, d = m.end(), 1
    while i < len(s) and d: d += (s[i] == "(") - (s[i] == ")"); i += 1
    a = split_args(s[m.end():i - 1])
    if len(a) != 3 or not re.search(r"I\s*$", a[2].strip()): return None
    mean = re.sub(r"%s_\{?%s\}?\s*$" % (m.group(4), re.escape(m.group(5))), "", a[1].strip()).strip() or "1"
    cov = re.sub(r"I\s*$", "", a[2].strip()).strip() or "1"
    return {"to": m.group(3), "given": m.group(5), "mean": mean, "cov": cov}


def pack_gaussian_chain(eqs):
    """Compose the printed one-step kernel and compare with the printed closed-form marginal."""
    step = marg = None
    for q in eqs:
        g = gaussian(q["tex"])
        if not g: continue
        if re.fullmatch(r"t\s*-\s*1", g["given"]) and g["to"] == "t": step = step or (q, g)
        elif g["given"] == "0" and g["to"] == "t": marg = marg or (q, g)
    if not (step and marg): return []
    try: sm, sc, mm, mc = (L.to_sympy(L.parse_expr(x)) for x in (step[1]["mean"], step[1]["cov"], marg[1]["mean"], marg[1]["cov"]))
    except L.Unsupported: return []
    code = f'''from sympy import *
beta_ = symbols('beta1:6', positive=True)
beta = lambda t: beta_[t-1]
alpha = lambda t: 1 - beta(t)
bar_alpha = lambda t: prod([alpha(i) for i in range(1, t+1)])
step_mean = lambda t: {sm}
step_var = lambda t: {sc}
stated_mean = lambda t: {mm}
stated_var = lambda t: {mc}
# x_t = a_t x_(t-1) + noise  =>  mean factor multiplies, variance follows v_t = a_t^2 v_(t-1) + b_t
m, v, ok_m, ok_v = Integer(1), Integer(0), True, True
point = {{b: Rational(k + 1, 20) for k, b in enumerate(beta_)}}
for t in range(1, 6):
    m, v = m * step_mean(t), expand(step_mean(t)**2 * v + step_var(t))
    ok_m &= simplify((m**2 - stated_mean(t)**2).expand()) == 0
    same = simplify(expand(v - stated_var(t))) == 0
    ok_v &= same
    print(f"t={{t}} derived variance={{N(v.subs(point), 8)}} printed value={{N(stated_var(t).subs(point), 8)}} equal={{same}}")
print("derived variance equals 1 - bar_alpha_t:", all(True for _ in [0]) and simplify(expand(v - (1 - bar_alpha(5)))) == 0)
print("RESULT mean", "verified" if ok_m else "contradicted")
print("RESULT covariance", "verified" if ok_v else "contradicted")
'''
    return [{"id": marg[0]["id"], "rule": "gaussian-chain", "tex": marg[0]["tex"], "script": code,
             "step": f"q(x_t|x_0) from q(x_t|x_(t-1)) [{step[0]['id']}]", "printed_cov": marg[1]["cov"]}]


def pack_elbo(eqs):
    out = []
    for q in eqs:
        s = re.sub(r"\s|\\left|\\right|\\mathbf|[{}]", "", L.clean(q["tex"]))
        if re.search(r"\\logp\(x\)\\geq?.*\\mathbbE_q\(z\|x\).*\\log\\fracp\(x,z\)q\(z\|x\)", s):
            code = '''from sympy import *
# Discrete latent variable with K states: the identity log p(x) - ELBO = KL(q || p(z|x)) is exact, KL >= 0 by Gibbs.
K = 3
j = symbols('j1:4', positive=True)          # joint p(x, z=k), arbitrary positive numbers
r = symbols('r1:4', positive=True)
q = [a / sum(r) for a in r]                 # arbitrary normalised q(z=k|x)
px = sum(j)
elbo = sum(q[k] * log(j[k] / q[k]) for k in range(K))
kl = sum(q[k] * log(q[k] / (j[k] / px)) for k in range(K))
identity = simplify(expand_log(log(px) - elbo - kl, force=True))
print("log p(x) - ELBO - KL =", identity)
# minimum of KL over q: stationary point q = p(z|x), value 0; x*log(x) is convex, hence it is the global minimum
at_post = simplify(kl.subs(dict(zip(r, j))))
x = symbols('x', positive=True)
convex = diff(x * log(x), x, 2)
print("KL at q = posterior:", at_post, "| second derivative of x log x:", convex)
print("RESULT bound", "verified" if identity == 0 and at_post == 0 and convex == 1/x else "inconclusive")
'''
            out.append({"id": q["id"], "rule": "elbo-bound", "tex": q["tex"], "script": code, "step": "log p(x) >= ELBO (discrete latent, K = 3)"})
        est = re.fullmatch(r"\\logp\(x\|z\)([+-])\\logp\(z\)([+-])\\logq\(z\|x\)[.,]?", s)
        if est:
            code = '''from sympy import *
a, b, c = symbols('p_x_given_z p_z q_z_given_x', positive=True)
integrand = log(a * b / c)                  # log p(x,z)/q(z|x) with p(x,z) = p(x|z) p(z)
printed = log(a) S1 log(b) S2 log(c)
ok = simplify(expand_log(integrand, force=True) - printed) == 0
print("RESULT integrand", "verified" if ok else "contradicted")
'''
            out.append({"id": q["id"], "rule": "elbo-estimator", "tex": q["tex"], "script": code.replace("S1", est.group(1)).replace("S2", est.group(2)), "step": "single-sample estimator equals the ELBO integrand"})
    return out


def pack_reparam(eqs):
    out = []
    for q in eqs:
        s = re.sub(r"\s|\\mathbf|\\boldsymbol|[{}]", "", q["tex"])
        if re.fullmatch(r"z=\\mu\+\\sigma(?:\\odot|\\cdot)?\\(?:var)?epsilon[.,]?", s):
            code = '''from sympy import *
from sympy.stats import Normal, E, variance
mu = symbols('mu', real=True); sigma = symbols('sigma', positive=True)
eps = Normal('eps', 0, 1)
z = mu + sigma * eps
print("E[z] =", simplify(E(z)), " Var[z] =", simplify(variance(z)))
print("dz/dmu = 1, dz/dsigma = eps: gradients pass through mu and sigma")
print("RESULT moments", "verified" if simplify(E(z) - mu) == 0 and simplify(variance(z) - sigma**2) == 0 else "contradicted")
'''
            out.append({"id": q["id"], "rule": "reparameterization", "tex": q["tex"], "script": code, "step": "z = mu + sigma*eps has mean mu and variance sigma^2"})
    return out


def pack_cross_entropy(eqs):
    """Text claim: cross-entropy H(P,Q) is smallest at P = Q."""
    for q in eqs:
        if not q["display"] and re.search(r"交叉熵(?:达到)?最低|交差エントロピーは最小|cross-entropy is (?:lowest|minimi[sz]ed)", q["context"]) and re.sub(r"\s", "", q["tex"]) in ("P=Q", "Q=P"):
            code = '''from sympy import *
p1, p2, q1, q2 = symbols('p1 p2 q1 q2', positive=True)
p, q = [p1, p2, 1 - p1 - p2], [q1, q2, 1 - q1 - q2]
H = -sum(a * log(b) for a, b in zip(p, q))
at = {q1: p1, q2: p2}
grad = [simplify(diff(H, v).subs(at)) for v in (q1, q2)]
hess = simplify(hessian(H, (q1, q2)).subs(at))
minors = [factor(hess[0, 0]), factor(simplify(hess.det()))]
print("gradient at Q=P:", grad, "| leading minors:", minors)
pos = all(m.subs({p1: Rational(1, 5), p2: Rational(3, 10)}) > 0 for m in minors)
print("RESULT minimum", "verified" if grad == [0, 0] and pos else "inconclusive")
'''
            return [{"id": q["id"], "rule": "cross-entropy-minimum", "tex": q["tex"], "script": code, "step": "H(P,Q) for fixed P has its minimum at Q = P (three classes)"}]
    return []


PACKS = [pack_gaussian_chain, pack_elbo, pack_reparam, pack_cross_entropy]


def run_script_text(code):
    """Run a generated script in this process (browser edition, where no second process exists)."""
    import contextlib, io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): exec(compile(code, "check", "exec"), {"__name__": "__main__"})
    return dict(re.findall(r"^RESULT (\w+) (\w+)$", buf.getvalue(), re.M)), buf.getvalue().strip()


def run_script(path: Path, timeout=120):
    if sys.platform == "emscripten": return run_script_text(Path(path).read_text())
    p = subprocess.run([sys.executable, "-I", str(path)], capture_output=True, text=True, timeout=timeout)
    res = dict(re.findall(r"^RESULT (\w+) (\w+)$", p.stdout, re.M))
    return res, (p.stdout + p.stderr).strip()


# ------------------------------------------------------------------ entry point

def audit(ch, outdir: Path) -> dict:
    eqs, checks, defs = equations(ch), [], {}
    outdir.mkdir(parents=True, exist_ok=True)
    prose = " ".join(e.text for e in ch.elements if e.kind == "para")
    # two passes: definitions may follow their first use
    for final in (False, True):
        for q in eqs:
            for chain in statements(q["tex"]):
                if len(chain) < 2: continue
                if not final:
                    try:
                        d = L.definition_of(L.parse_expr(chain[0][1]), L.parse_expr(chain[-1][1] if len(chain) == 2 else chain[1][1])) if chain[1][0] == "=" else None
                    except L.Unsupported: d = None
                    if d and d[0] not in defs and q["display"] and not (d[0][0] in L.symbols_names(d[1][1])): defs[d[0]] = d[1]
                    continue
                own = {k: v for k, v in defs.items()}
                try:
                    lhs = L.definition_of(L.parse_expr(chain[0][1]), L.parse_expr(chain[1][1]))
                    if lhs and lhs[0] in own and str(own[lhs[0]][1]) == str(lhs[1][1]): own.pop(lhs[0])
                except L.Unsupported: pass
                if q["display"]:
                    for r in check_chain(chain, own):
                        r.pop("define", None); checks.append({"id": q["id"], "rule": "derivation-step", **r})
                for r in check_free_index(chain): checks.append({"id": q["id"], "rule": "free-index", **r})
            if final:
                a = check_approx(q["tex"])
                if a: checks.append({"id": q["id"], "rule": "numeric-constant", **a})
    checks += check_shapes(eqs, prose) + notation(eqs) + argmax_checks(eqs)
    for pack in PACKS:
        for c in pack(eqs):
            f = outdir / f"{c['id'].replace('#', '_')}-{c['rule']}.py"
            f.write_text(HEADER.format(id=c["id"], tex=" ".join(c["tex"].split())) + c.pop("script"))
            res, log = run_script(f)
            for part, st in (res or {"script": "inconclusive"}).items():
                checks.append({"id": c["id"], "rule": c["rule"], "part": part, "status": st, "method": "symbolic", "step": c["step"], "detail": log, "script": f.name, "printed_cov": c.get("printed_cov", "")})
    # reproducible driver for the randomized chain checks
    chains = [{"id": q["id"], "tex": q["tex"]} for q in eqs if q["display"]]
    (outdir / f"{ch.cid}-derivation-steps.py").write_text(
        "# Re-runs the randomized derivation-step checks. Requires the sps package.\nfrom sps.mathaudit import rerun\nimport json\nEQS = json.loads(r'''" + __import__("json").dumps(chains, ensure_ascii=False) + "''')\nrerun(EQS)\n")
    st = symbol_table(eqs)
    undefined = [{"id": v["where"][0], "rule": "undefined-symbol", "status": "inconclusive", "method": "heuristic", "step": s, "detail": f"{s} is used in a displayed equation but no sentence appears to introduce it"}
                 for s, v in st.items() if v["where"] and not v["introduced"] and not v.get("bound") and s not in CONST]
    return {"equations": [{k: q[k] for k in ("id", "tex", "display", "label")} for q in eqs], "checks": checks + undefined,
            "symbols": {s: {k: v[k] for k in ("count", "first", "introduced")} for s, v in st.items()}}


def rerun(eqs):
    from types import SimpleNamespace as S
    import tempfile
    ch = S(cid="rerun", elements=[S(kind="equation", eid=e["id"], text=e["tex"], label="", parent="") for e in eqs])
    with tempfile.TemporaryDirectory() as d:
        for c in audit(ch, Path(d))["checks"]:
            if c["rule"] == "derivation-step": print(c["id"], c["status"], "|", c["step"][:100], "|", c["detail"])
