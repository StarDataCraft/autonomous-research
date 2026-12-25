"""Figure and table audit, asset inventory and rights-review checklist."""
from __future__ import annotations
import csv, re, xml.etree.ElementTree as ET
from pathlib import Path
import yaml
from .ingest import refs


def assets(root, lang=None):
    """`languages: [ja]` limits a replacement image to one edition; other editions keep the original."""
    f = Path(root) / "assets.yaml"
    return {a["src"]: a for a in (yaml.safe_load(f.read_text()) or []) if not lang or lang in a.get("languages", [lang])} if f.exists() else {}


def locate(root, ch, src, reg):
    a = reg.get(src) or reg.get(Path(src).name)
    if a and a.get("file"): return Path(root) / a["file"], a
    if re.match(r"https?:", src): return None, a
    for base in (Path("."), Path(root), (Path(root) / ch.provenance.get("original_copy", "x")).parent, Path(ch.provenance.get("imported_from", ".")).parent):
        for s in (src, src + ".pdf", src + ".png"):
            if src and (base / s).is_file(): return base / s, a
    return None, a


def audit(root, ch, number, profile):
    reg, xr = assets(root), refs(ch)[0]
    used, out = {t for _, t, _ in xr}, []
    width_in, dpi_min = profile.get("figure_width_mm", 120) / 25.4, profile.get("min_dpi", 300)
    for e in ch.elements:
        if e.kind not in ("figure", "table"): continue
        cap = e.attrs.get("caption", "").strip()
        r = {"eid": e.eid, "kind": e.kind, "label": e.label, "number": number.get(e.eid, ("", ""))[1], "caption": cap, "src": e.attrs.get("src", "")[:200], "issues": []}
        add = lambda rule, sev, d: r["issues"].append({"rule": rule, "severity": sev, "detail": d})
        if not cap: add("missing-caption", "high", f"{e.kind} has no caption")
        elif re.fullmatch(r"[\w\-. ]+\.(?:png|jpe?g|svg|gif|pdf)", cap): add("placeholder-caption", "high", f"caption is a file name: {cap}")
        if not e.label: add("no-label", "low", f"{e.kind} has no label, so the text cannot refer to it by number")
        elif e.label not in used: add("unreferenced", "medium", f"{e.kind} {e.label} is never referred to in the text")
        if e.kind == "figure":
            f, a = locate(root, ch, e.attrs.get("src", ""), reg)
            r["license"] = (a or {}).get("license", ""); r["rights_status"] = (a or {}).get("rights_status", "unreviewed")
            if not f or not f.exists(): add("missing-file", "critical", f"image not available locally: {r['src'][:90]}")
            else:
                r["file"] = str(f); r["original_src_ok"] = not a
                if f.suffix.lower() == ".svg":
                    r["type"] = "vector"
                    fs = [float(x) for x in re.findall(r"font-size[:=]\"?(\d+(?:\.\d+)?)", f.read_text(errors="ignore"))]
                    if fs and min(fs) < 6: add("small-label", "medium", f"smallest label is {min(fs)} units; may be unreadable in print")
                elif f.suffix.lower() == ".pdf": r["type"] = "vector"
                else:
                    from PIL import Image
                    with Image.open(f) as im: r["pixels"] = im.size
                    d = r["pixels"][0] / width_in; r["type"], r["dpi_at_print_width"] = "raster", round(d)
                    if d < dpi_min: add("low-resolution", "medium" if d >= 150 else "high", f"{r['pixels'][0]} px over {profile.get('figure_width_mm', 120)} mm is {d:.0f} dpi; profile requires {dpi_min}")
            if not r["license"]: add("rights-unknown", "high", "no licence or permission recorded for this image")
            elif r["rights_status"] != "cleared": add("rights-review", "low", f"licence recorded ({r['license']}) but not yet cleared by a person")
        elif e.attrs.get("rows", 0) == 0: add("empty-table", "high", "table has no rows")
        out.append(r)
    return out


def write_inventory(rows, path: Path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["element", "kind", "number", "caption", "file", "source", "type", "pixels", "licence", "rights status", "rights holder contacted?", "permission reference", "reviewer", "issues"])
        for r in rows: w.writerow([r["eid"], r["kind"], r["number"], r["caption"], r.get("file", ""), r["src"], r.get("type", ""), "x".join(map(str, r.get("pixels", ()))), r.get("license", ""), r.get("rights_status", ""), "", "", "", "; ".join(i["rule"] for i in r["issues"])])
