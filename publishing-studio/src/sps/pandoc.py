"""Thin wrapper around the pandoc executable plus small AST helpers."""
from __future__ import annotations
import json, subprocess

# One Markdown dialect is used for every internal round trip (segments, translations, export).
MD = ("markdown+tex_math_dollars+east_asian_line_breaks+lists_without_preceding_blankline"
      "+bracketed_spans+link_attributes+footnotes+pipe_tables+citations"
      "-blank_before_header-smart-auto_identifiers-implicit_header_references")
MD_OUT = ("markdown+tex_math_dollars+bracketed_spans+link_attributes+footnotes+pipe_tables"
          "+citations-smart-grid_tables-simple_tables-multiline_tables")
SEP = "SPSSEGMENTBOUNDARY"


class PandocError(RuntimeError):
    pass


def run(args, data: bytes | str = b"", cwd=None) -> bytes:
    if isinstance(data, str):
        data = data.encode()
    p = subprocess.run(["pandoc", *map(str, args)], input=data, capture_output=True, cwd=cwd, timeout=300)
    if p.returncode:
        raise PandocError(p.stderr.decode(errors="replace")[:4000])
    return p.stdout


def read_text(text: str, fmt: str = MD, extra=(), cwd=None) -> dict:
    ast = json.loads(run(["-f", fmt, "-t", "json", *extra], text, cwd))
    for link in [n for n in walk(ast["blocks"]) if n["t"] == "Link"]:      # [@handle](url) is a name, not a citation
        link["c"][1] = [y for x in link["c"][1] for y in (x["c"][1] if x["t"] == "Cite" else [x])]
    return ast


def wrap(blocks, like: dict | None = None, meta=None) -> dict:
    return {"pandoc-api-version": (like or {}).get("pandoc-api-version", [1, 23, 1]),
            "meta": meta or {}, "blocks": blocks}


def write(ast: dict, fmt: str, extra=(), cwd=None) -> bytes:
    return run(["-f", "json", "-t", fmt, "--wrap=none", *extra], json.dumps(ast), cwd)


def inlines_to_md(list_of_inlines: list) -> list[str]:
    """Render many inline lists to Markdown in a single pandoc call."""
    if not list_of_inlines:
        return []
    blocks = []
    for inl in list_of_inlines:
        blocks += [{"t": "Para", "c": inl or [{"t": "Str", "c": ""}]},
                   {"t": "Para", "c": [{"t": "Str", "c": SEP}]}]
    parts = write(wrap(blocks), MD_OUT).decode().split(SEP)
    return [p.strip() for p in parts[: len(list_of_inlines)]]


def md_to_inlines(mds: list[str]) -> list[list]:
    """Parse many Markdown segments to inline lists in a single pandoc call."""
    if not mds:
        return []
    ast = read_text(f"\n\n{SEP}\n\n".join(m.strip() or "&nbsp;" for m in mds))
    out, cur = [], []
    for b in ast["blocks"]:
        if b["t"] == "Para" and b["c"] == [{"t": "Str", "c": SEP}]:
            out.append(cur); cur = []
        else:
            if b["t"] not in ("Para", "Plain"):
                raise ValueError(f"segment {len(out)} is not a single paragraph (got {b['t']}): {mds[len(out)][:80]!r}")
            if cur:
                cur.append({"t": "LineBreak"})
            cur += b["c"]
    out.append(cur)
    if len(out) != len(mds):
        raise ValueError(f"segment count changed: {len(mds)} -> {len(out)}")
    return out


def walk(node):
    """Yield every {'t':...} node, depth first."""
    if isinstance(node, dict):
        if "t" in node:
            yield node
        for v in node.values():
            yield from walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from walk(v)


def plain(node) -> str:
    """Readable plain text; math is kept as $...$ so sentence context survives."""
    if isinstance(node, list):
        return "".join(plain(n) for n in node)
    if not isinstance(node, dict):
        return ""
    t, c = node.get("t"), node.get("c")
    if t == "Str": return c
    if t in ("Space", "SoftBreak", "LineBreak"): return " "
    if t == "Code": return f"`{c[1]}`"
    if t == "Math": return f"${c[1]}$"
    if t == "Quoted": return ("“%s”" if c[0]["t"] == "DoubleQuote" else "‘%s’") % plain(c[1])
    if t in ("Emph", "Strong", "Strikeout", "Superscript", "Subscript", "SmallCaps", "Underline", "Para", "Plain"): return plain(c)
    if t in ("Link", "Span"): return plain(c[1])
    if t == "Cite": return plain(c[1])
    if t == "Header": return plain(c[2])
    if t in ("Image", "Note", "RawInline"): return ""
    return ""
