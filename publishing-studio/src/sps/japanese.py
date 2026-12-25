"""Chinese -> Japanese rewriting workflow: segments, drafting adapters, integrity checks, Japanese lint.

No adapter approves anything. Drafts enter change tracking as proposals; only a named human can accept."""
from __future__ import annotations
import json, re, subprocess, urllib.request
from collections import Counter
from pathlib import Path

LINK = re.compile(r"\]\(((?:[^()]|\([^)]*\))*)\)")


def tokens(md):
    """Everything that must survive translation untouched."""
    s = md.replace("\\$", "")
    math = [re.sub(r"\s|\\text\{[^{}]*\}", "", a or b) for a, b in re.findall(r"\$\$(.+?)\$\$|\$([^$]+)\$", s, re.S)]
    s = re.sub(r"\$\$.+?\$\$|\$[^$]+\$", " ", s, flags=re.S)
    code = re.findall(r"`([^`]+)`", s); s = re.sub(r"`[^`]+`", " ", s)
    links = LINK.findall(s); s = LINK.sub("]", s)
    cites = re.findall(r"@([\w.:\-]+)", s); s = re.sub(r"@[\w.:\-]+|\{[^}]*\}", " ", s)
    nums = re.findall(r"\d+(?:\.\d+)?", s)
    return {"math": Counter(math), "code": Counter(code), "links": Counter(links), "citations": Counter(cites), "numbers": Counter(nums)}


HAN_NUM = {"1": "一|单|单位|首|第一|每|个|某", "2": "两|二|双", "3": "三", "4": "四", "5": "五", "6": "六", "7": "七", "8": "八", "9": "九", "10": "十"}


def integrity(src, tgt):
    a, b, out = tokens(src), tokens(tgt), []
    for k in a:
        lost, new = a[k] - b[k], b[k] - a[k]
        if k == "numbers":   # 两个 -> 2 つ is a change of notation, not of content
            new = Counter({n: c for n, c in new.items() if not re.search(HAN_NUM.get(n, "$^"), src)})
        if lost or new:
            out.append({"rule": f"integrity-{k}", "severity": "low" if k == "numbers" else "high", "lost": list(lost.elements()), "added": list(new.elements()),
                        "detail": f"{k} changed: " + "; ".join(x for x in (f"missing {list(lost)[:4]}" if lost else "", f"added {list(new)[:4]}" if new else "") if x)})
    r = len(re.sub(r"\$[^$]*\$", "", tgt)) / max(1, len(re.sub(r"\$[^$]*\$", "", src)))
    if len(src) > 40 and r < 0.75: out.append({"rule": "possible-omission", "severity": "medium", "detail": f"Japanese is only {r:.2f} times the source length; check that nothing was dropped"})
    return out


def prose(md):
    s = re.sub(r"\$\$.+?\$\$|\$[^$]+\$", "X", md, flags=re.S)
    s = LINK.sub("]", re.sub(r"`[^`]+`", "X", s))
    return re.sub(r"\{[^}]*\}|[*\[\]]", "", s)


POLITE = re.compile(r"(?:です|ます|ません|ました|でした|でしょう|ください|ましょう)(?:か)?[。．]?$")
PLAIN = re.compile(r"(?:である|だ|する|した|ない|れる|られる|なる|いる|ある|できる|よい|う|く|る|た|い)(?:か)?[。．]?$")
ZH_RESIDUE = re.compile(r"我们|这|它们|该模型|可以|以及|例如|因此|通过|没有|什么")


def lint(md, profile=None):
    """Mechanical style rules for Japanese technical prose. Naturalness itself needs a human editor."""
    p, out, s = profile or {}, [], prose(md)
    add = lambda r, sev, d: out.append({"rule": r, "severity": sev, "detail": d})
    odd = sorted({c for c in s if "\u3400" <= c <= "\u9fff" and not in_jis(c)})
    if odd: add("simplified-character", "high", "characters outside JIS X 0213 (Chinese forms?): " + "".join(odd))
    z = ZH_RESIDUE.search(s)
    if z: add("chinese-residue", "high", f"looks like untranslated Chinese: {z.group(0)}")
    want = p.get("register", "dearu")
    for sent in filter(None, (x.strip() for x in re.split(r"(?<=[。．！？])", s))):
        if not re.search(r"[。．]$", sent): continue
        if want == "dearu" and POLITE.search(sent): add("register-mix", "medium", f"desu/masu ending in a de-aru text: …{sent[-14:]}")
        if want == "desumasu" and not POLITE.search(sent) and PLAIN.search(sent): add("register-mix", "medium", f"plain ending in a desu/masu text: …{sent[-14:]}")
        if len(sent) > p.get("max_sentence", 110): add("long-sentence", "low", f"{len(sent)} characters: {sent[:24]}…")
    tt = p.get("punctuation", "、。")
    bad = {"、。": "，．", "，．": "、。", "，。": "、．"}[tt]
    if re.search(f"(?<=[\u3040-\u9fff])[{bad}]", s): add("punctuation-style", "medium", f"profile uses {tt}")
    if re.search(r"(?<=[\u3040-\u9fff])[,;:?!](?=[\u3040-\u9fff\s]|$)", s): add("halfwidth-punctuation", "low", "half-width punctuation after Japanese text")
    m = re.search(r"(?:[^のX、。]{1,8}の){4,}", s)
    if m: add("no-chain", "low", f"four or more linked の: {m.group(0)[:30]}")
    if re.search(r"することが(?:でき|可能)", s): add("wordy", "low", "することができる: できる is usually enough")
    for a, b in (("(", ")"), ("（", "）"), ("「", "」"), ("『", "』")):
        if s.count(a) != s.count(b): add("unbalanced-brackets", "medium", f"{a}{b}")
    return out


def in_jis(c):
    try: c.encode("euc_jis_2004"); return True
    except UnicodeEncodeError: return False


AMBIG = [(r"这(?:也|就)?(?:是|会)|这种方式", "referent of 这 may need to be named"), (r"或者|与/或|和/或", "scope of the alternative"), (r"[^。；]{95,}", "very long sentence; the modifier scope should be confirmed"),
         (r"[A-Z][a-z]+(?:\s+[a-z']+){6,}", "untranslated English sentence left in the source")]


def ambiguities(md):
    s = prose(md)
    return [{"rule": "ambiguous-source", "detail": d, "excerpt": m.group(0)[:60]} for p, d in AMBIG if (m := re.search(p, s))]


# ------------------------------------------------------------------ drafting adapters

class Adapter:
    name = "none"
    def draft(self, segments: list[dict]) -> dict[str, dict]:
        """segments: [{eid, md, terms}] -> {eid: {ja, alternatives, corrections, actor}}"""
        return {}


class FileAdapter(Adapter):
    """Reads drafts prepared outside the tool (a translator, or an AI session). Format per segment:

        == ch02.para.0001
        Japanese Markdown on one or more lines
        ?? alternative phrasing (optional, repeatable)
        !! correction | reason | evidence (optional, marks a substantive change)
    """
    name = "file"
    def __init__(self, path, **_): self.path = Path(path)

    def draft(self, segments):
        out, cur, want = {}, None, {s["eid"] for s in segments}
        actor = "imported draft"
        for l in self.path.read_text().split("\n"):
            if l.startswith("%% actor:"): actor = l[9:].strip()
            elif l.startswith("%%"): continue
            elif l.startswith("== "): cur = out.setdefault(l[3:].strip(), {"ja": [], "alternatives": [], "corrections": [], "actor": actor})
            elif cur is None: continue
            elif l.startswith("?? "): cur["alternatives"].append(l[3:].strip())
            elif l.startswith("!! "):
                k, r, e = (l[3:].split(" | ") + ["", ""])[:3]; cur["corrections"].append({"kind": k.strip(), "reason": r.strip(), "evidence": e.strip()})
            else: cur["ja"].append(l)
        for v in out.values(): v["ja"] = "\n".join(v["ja"]).strip()
        return {k: v for k, v in out.items() if k in want and v["ja"]}


class CommandAdapter(Adapter):
    """Pipes JSON segments to any local program (e.g. a llama.cpp wrapper) and reads JSON back."""
    name = "command"
    def __init__(self, command, **_): self.command = command
    def draft(self, segments):
        p = subprocess.run(self.command, input=json.dumps(segments, ensure_ascii=False), capture_output=True, text=True, timeout=3600)
        if p.returncode: raise RuntimeError(p.stderr[-800:])
        return {k: {"alternatives": [], "corrections": [], "actor": f"command:{self.command[0]}", **v} for k, v in json.loads(p.stdout).items()}


class LocalHTTPAdapter(Adapter):
    """OpenAI-compatible chat endpoint on this machine. Remote hosts are refused so that an unpublished
    manuscript cannot leave the computer by accident."""
    name = "local-http"
    PROMPT = ("You translate Chinese technical prose into precise Japanese academic prose (de-aru style). Keep every $math$, `code`, link, "
              "citation and number unchanged. Do not omit or add content. Use these terms: {terms}. Return only the Japanese Markdown.")
    def __init__(self, url="http://127.0.0.1:11434/v1/chat/completions", model="", **_):
        from urllib.parse import urlparse
        if urlparse(url).hostname not in ("127.0.0.1", "localhost", "::1"): raise ValueError("only a model server on this machine is allowed")
        self.url, self.model = url, model
    def draft(self, segments):
        out = {}
        for s in segments:
            body = {"model": self.model, "temperature": 0, "messages": [{"role": "system", "content": self.PROMPT.format(terms=s["terms"])}, {"role": "user", "content": s["md"]}]}
            r = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=600) as f: t = json.load(f)["choices"][0]["message"]["content"].strip()
            out[s["eid"]] = {"ja": t, "alternatives": [], "corrections": [], "actor": f"local model {self.model}"}
        return out


ADAPTERS = {a.name: a for a in (Adapter, FileAdapter, CommandAdapter, LocalHTTPAdapter)}


def run_adapter(pj, adapter: Adapter, chapters=None):
    """Create proposals for segments that have none, or whose draft text changed."""
    from . import terms as T
    tm = T.all_terms(pj); zf = T.matcher(tm, "zh")
    segs = [{"eid": e.eid, "md": e.md, "terms": {tm[i]["zh"]: tm[i]["ja"] for _, i, _ in zf(e.md)}} for c in pj.chapters() if not chapters or c.cid in chapters for e in c.elements if e.translatable]
    cur = current(pj); n = 0
    for eid, d in adapter.draft(segs).items():
        src = next(s["md"] for s in segs if s["eid"] == eid)
        if eid in cur and (cur[eid]["proposed"] == d["ja"] and cur[eid]["original"] == src or cur[eid]["reviewer_type"] == "human"): continue
        corr = d["corrections"]
        pj.propose(eid, src, d["ja"], "; ".join(c["reason"] for c in corr) or "Japanese draft",
                   json.dumps({"corrections": corr, "alternatives": d["alternatives"]}, ensure_ascii=False), d["actor"], "automation", "translation", "correction" if corr else "translation")
        n += 1
    return n


def current(pj) -> dict:
    """Latest non-rejected proposal per element."""
    out = {}
    for c in pj.changes("translation"):
        if c["status"] != "rejected": out[c["eid"]] = c
    return out
