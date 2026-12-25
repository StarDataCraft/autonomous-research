"""SQLite project store. Event tables are append-only (enforced by triggers), so every
decision and every superseded wording stays recoverable."""
from __future__ import annotations
import difflib, json, sqlite3, shutil, os
from datetime import datetime, timezone
from pathlib import Path
import yaml
from .ingest import Chapter, Element, parse, discover, sha256

SCHEMA = """
CREATE TABLE IF NOT EXISTS version(id INTEGER PRIMARY KEY, cid TEXT, seq INT, created TEXT, provenance TEXT, ast TEXT, UNIQUE(cid,seq));
CREATE TABLE IF NOT EXISTS element(version_id INT, eid TEXT, ord INT, data TEXT, sha TEXT, PRIMARY KEY(version_id,eid));
CREATE TABLE IF NOT EXISTS result(kind TEXT, key TEXT, created TEXT, data TEXT, PRIMARY KEY(kind,key));
CREATE TABLE IF NOT EXISTS change(id TEXT PRIMARY KEY, eid TEXT, field TEXT, original TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS change_event(n INTEGER PRIMARY KEY, change_id TEXT, at TEXT, action TEXT, proposed TEXT,
  reason TEXT, evidence TEXT, category TEXT, actor TEXT, actor_type TEXT);
CREATE TABLE IF NOT EXISTS term_event(n INTEGER PRIMARY KEY, term_id TEXT, at TEXT, action TEXT, data TEXT, actor TEXT, actor_type TEXT);
CREATE TABLE IF NOT EXISTS finding_event(n INTEGER PRIMARY KEY, finding_id TEXT, at TEXT, status TEXT, note TEXT, actor TEXT, actor_type TEXT);
"""
APPEND_ONLY = ("change", "change_event", "term_event", "finding_event", "version", "element")
ACTIONS = {"propose", "accept", "reject", "revise", "defer"}
STATUS = {"propose": "pending", "accept": "accepted", "reject": "rejected", "revise": "pending", "defer": "deferred"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Project:
    def __init__(self, root: Path):
        self.root = Path(root)
        cfg = self.root / "studio.yaml"
        if not cfg.exists(): raise FileNotFoundError(f"{cfg} not found; run `sps init` first")
        self.config = yaml.safe_load(cfg.read_text()) or {}
        self.db = sqlite3.connect(self.root / "studio.db", timeout=30, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        for t in APPEND_ONLY:
            for op in ("UPDATE", "DELETE"):
                self.db.execute(f"CREATE TRIGGER IF NOT EXISTS {t}_{op} BEFORE {op} ON {t} "
                                f"BEGIN SELECT RAISE(ABORT,'{t} is append-only'); END")
        self.db.commit()

    @classmethod
    def init(cls, root: Path, **cfg):
        root = Path(root); root.mkdir(parents=True, exist_ok=True)
        f = root / "studio.yaml"
        if f.exists(): raise FileExistsError(f)
        f.write_text(yaml.safe_dump({"title": root.name, "source_lang": "zh", "target_lang": "ja", **cfg}, allow_unicode=True, sort_keys=False))
        return cls(root)

    # ---- manuscripts
    def import_path(self, path: Path, cid: str | None = None, license: str = "", source_url: str = "", tabs=("pytorch", "all")):
        """Import a file or directory. Originals are stored read-only under originals/<sha>/."""
        done = []
        files = discover(Path(path))
        for f in files:
            existing = [r["cid"] for r in self.db.execute("SELECT DISTINCT cid FROM version ORDER BY id")]
            c = cid if cid and len(files) == 1 else self._cid_for(f.name) or f"ch{len(existing)+1:02d}"
            raw = f.read_bytes(); h = sha256(raw)
            keep = self.root / "originals" / h[:12] / f.name
            if not keep.exists():
                keep.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(f, keep); os.chmod(keep, 0o444)
            # LaTeX resolves \input relative to the source tree, so parse in place, from the untouched file
            ch = parse(f if f.suffix == ".tex" else keep, c, self.root / "media", tabs)
            ch.provenance |= {"imported": now(), "original_copy": str(keep.relative_to(self.root)),
                              "imported_from": str(f), "license": license or "UNSPECIFIED", "source_url": source_url}
            self._save(ch); done.append(ch)
        return done

    def _cid_for(self, name):
        for r in self.db.execute("SELECT cid, provenance FROM version ORDER BY id DESC"):
            if json.loads(r["provenance"])["source_file"] == name: return r["cid"]

    def _save(self, ch: Chapter):
        old = self.chapter(ch.cid)
        if old: ch.provenance["id_mapping"] = remap_ids(old.elements, ch.elements)
        seq = self.db.execute("SELECT COALESCE(MAX(seq),0)+1 FROM version WHERE cid=?", (ch.cid,)).fetchone()[0]
        cur = self.db.execute("INSERT INTO version(cid,seq,created,provenance,ast) VALUES(?,?,?,?,?)",
                              (ch.cid, seq, now(), json.dumps(ch.provenance, ensure_ascii=False), json.dumps(ch.ast, ensure_ascii=False)))
        self.db.executemany("INSERT INTO element VALUES(?,?,?,?,?)",
                            [(cur.lastrowid, e.eid, e.order, json.dumps(e.to_dict(), ensure_ascii=False), e.sha) for e in ch.elements])
        self.db.commit()

    def chapter(self, cid, seq=None) -> Chapter | None:
        q = "SELECT * FROM version WHERE cid=? " + ("AND seq=?" if seq else "ORDER BY seq DESC LIMIT 1")
        r = self.db.execute(q, (cid, seq) if seq else (cid,)).fetchone()
        if not r: return None
        els = []
        for x in self.db.execute("SELECT data FROM element WHERE version_id=? ORDER BY ord", (r["id"],)):
            d = json.loads(x["data"]); d.pop("sha"); els.append(Element(**d))
        return Chapter(cid, json.loads(r["ast"]), els, json.loads(r["provenance"]) | {"seq": r["seq"]})

    def chapters(self) -> list[Chapter]:
        cids = [r["cid"] for r in self.db.execute("SELECT cid, MIN(id) i FROM version GROUP BY cid ORDER BY cid")]
        return [self.chapter(c) for c in cids]

    # ---- derived results (recomputable, therefore replaceable)
    def put(self, kind, items: dict):
        self.db.execute("DELETE FROM result WHERE kind=?", (kind,))
        self.db.executemany("INSERT INTO result VALUES(?,?,?,?)",
                            [(kind, k, now(), json.dumps(v, ensure_ascii=False, default=str)) for k, v in items.items()])
        self.db.commit()

    def get(self, kind) -> dict:
        return {r["key"]: json.loads(r["data"]) for r in self.db.execute("SELECT * FROM result WHERE kind=? ORDER BY rowid", (kind,))}

    # ---- change tracking
    def propose(self, eid, original, proposed, reason, evidence="", actor="", actor_type="automation",
                field="translation", category="translation"):
        n = self.db.execute("SELECT COUNT(*) FROM change").fetchone()[0] + 1
        cid = f"CH-{n:04d}"
        self.db.execute("INSERT INTO change VALUES(?,?,?,?,?)", (cid, eid, field, original, now()))
        self._event(cid, "propose", proposed, reason, evidence, category, actor, actor_type)
        return cid

    def _event(self, cid, action, proposed, reason, evidence, category, actor, actor_type):
        self.db.execute("INSERT INTO change_event(change_id,at,action,proposed,reason,evidence,category,actor,actor_type) VALUES(?,?,?,?,?,?,?,?,?)",
                        (cid, now(), action, proposed, reason, evidence, category, actor, actor_type))
        self.db.commit()

    def decide(self, cid, action, actor, actor_type="human", proposed=None, reason=""):
        if action not in ACTIONS - {"propose"}: raise ValueError(f"unknown action {action}")
        if action == "accept" and actor_type != "human":
            raise PermissionError("only a named human reviewer can accept a change")
        if not (actor or "").strip(): raise ValueError("a decision needs a reviewer name")
        cur = self.change(cid)
        if action == "revise" and not proposed: raise ValueError("revise needs the new wording")
        self._event(cid, action, proposed or cur["proposed"], reason or cur["reason"], cur["evidence"], cur["category"], actor, actor_type)

    def change(self, cid) -> dict:
        r = self.db.execute("SELECT * FROM change WHERE id=?", (cid,)).fetchone()
        if not r: raise KeyError(cid)
        ev = [dict(x) for x in self.db.execute("SELECT * FROM change_event WHERE change_id=? ORDER BY n", (cid,))]
        last = ev[-1]
        return {"id": cid, "eid": r["eid"], "field": r["field"], "original": r["original"], "proposed": last["proposed"],
                "reason": last["reason"], "evidence": last["evidence"], "category": last["category"],
                "reviewer": last["actor"], "reviewer_type": last["actor_type"], "status": STATUS[last["action"]], "history": ev}

    def changes(self, field=None) -> list[dict]:
        q = "SELECT id FROM change" + (" WHERE field=?" if field else "") + " ORDER BY id"
        return [self.change(r["id"]) for r in self.db.execute(q, (field,) if field else ()).fetchall()]

    # ---- finding triage
    def triage(self, fid, status, actor, note="", actor_type="human"):
        if status not in {"open", "confirmed", "dismissed", "fixed", "deferred"}: raise ValueError(status)
        self.db.execute("INSERT INTO finding_event(finding_id,at,status,note,actor,actor_type) VALUES(?,?,?,?,?,?)",
                        (fid, now(), status, note, actor, actor_type)); self.db.commit()

    def triage_state(self) -> dict:
        return {r["finding_id"]: dict(r) for r in self.db.execute("SELECT * FROM finding_event ORDER BY n")}


def remap_ids(old: list[Element], new: list[Element]) -> dict:
    """Carry IDs across re-imports: identical content first, then similar content between anchors."""
    sm = difflib.SequenceMatcher(None, [(e.kind, e.sha) for e in old], [(e.kind, e.sha) for e in new], autojunk=False)
    mp, stats = {}, {"kept": 0, "edited": 0, "new": 0, "removed": 0}
    for tag, a1, a2, b1, b2 in sm.get_opcodes():
        if tag == "equal":
            for o, n in zip(old[a1:a2], new[b1:b2]): mp[n.eid] = o.eid; stats["kept"] += 1
        else:
            pool = list(old[a1:a2])
            for n in new[b1:b2]:
                best = max((o for o in pool if o.kind == n.kind), default=None,
                           key=lambda o: difflib.SequenceMatcher(None, o.text, n.text).ratio())
                if best and difflib.SequenceMatcher(None, best.text, n.text).ratio() >= 0.5:
                    mp[n.eid] = best.eid; pool.remove(best); stats["edited"] += 1
                else: stats["new"] += 1
            stats["removed"] += len(pool)
    top: dict = {}
    for e in old + new:
        k, i = e.eid.rsplit(".", 1); top[k] = max(top.get(k, 0), int(i))
    final = {}
    for e in new:
        if e.eid in mp: final[e.eid] = mp[e.eid]
        else:
            k = e.eid.rsplit(".", 1)[0]; top[k] += 1; final[e.eid] = f"{k}.{top[k]:04d}"
    for e in new:
        e.section, e.parent = final.get(e.section, ""), final.get(e.parent, "")
        e.eid = final[e.eid]
    return stats
