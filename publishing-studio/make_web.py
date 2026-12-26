"""Packs the checker for the browser page: python make_web.py TARGET_DIR (the folder that holds check/)."""
import json, sys, zipfile, yaml
from pathlib import Path
here, out = Path(__file__).parent, Path(sys.argv[1]) / "check"
with zipfile.ZipFile(out / "engine/sps.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for m in ("__init__", "pandoc", "ingest", "store", "latexmath", "mathaudit", "codeaudit", "claims", "terms", "japanese", "review", "web"): z.write(here / f"src/sps/{m}.py", f"sps/{m}.py")
    z.writestr("yaml.py", "def safe_load(*a): raise RuntimeError('not used in the browser')\nsafe_dump = safe_load\n")      # only imported, never called
    z.writestr("sqlite3.py", "Row = object\n")
terms = [{k: t.get(k) for k in ("id", "zh", "zh_alt", "ja", "ja_alt", "en")} for t in yaml.safe_load((here / "sample/terms.yaml").read_text())]
(out / "engine/terms.json").write_text(json.dumps(terms, ensure_ascii=False))
