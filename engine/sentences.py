"""Split abstracts into sentences and tag what each one is doing.

Tags: problem (a stated weakness or failure), open (an explicitly open question),
claim (what the authors say they did or found), number (a reported quantity).
A discourse marker such as "however" or "despite" is never enough on its own.
"""
from __future__ import annotations

import re
from typing import List

from .models import Sentence

_ABBREV = re.compile(r"\b(e\.g|i\.e|et al|vs|cf|etc|fig|figs|eq|eqs|sec|resp|approx|dr|no|w\.r\.t|a\.k\.a)\.$", re.I)


def split_sentences(text: str) -> List[str]:
    text = " ".join((text or "").split())
    text = re.sub(r"(?<=[a-z)\]]{2})([.!?])(?=[A-Z][a-z]+[ ,])", r"\1 ", text)  # "phenomenon.Recently, we"
    parts = re.split(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9$\\])", text)
    out: List[str] = []
    for part in parts:
        if out and _ABBREV.search(out[-1]):
            out[-1] += " " + part
        elif part:
            out.append(part)
    return out


_I = re.I
# Words that report a weakness by themselves. Not after a hyphen: "band-limited" is a property.
_STRONG = re.compile(
    r"(?<![-\w])(limitations?|drawbacks?|shortcomings?|bottlenecks?|weakness(es)?|weaker|pitfalls?|fragile|brittle"
    r"|instabilit(y|ies)|unstable|fail(s|ed|ing)?|failures?(?![- ](detect|predict|mode|recover|analys|case))"
    r"|struggl(e|es|ed|ing)|suffer(s|ed|ing)?|degrades?|degradation|collaps(e|es|ed|ing)|diverges?"
    r"|hinder(s|ed|ing)?|hamper(s|ed|ing)?|imped(e|es|ed|ing)|prohibitive(ly)?|expensive|costly|inefficien(t|cy|cies)"
    r"|inaccura(te|cy|cies)|unreliable|inconsisten(t|cy|cies)|suboptimal|sub-optimal|insufficient(ly)?|inadequate(ly)?"
    r"|overlook(s|ed|ing)?|neglect(s|ed|ing)?|ineffective|impractical|infeasible|intractable|vulnerab(le|ility|ilities)"
    r"|overfit(s|ting)?|error-prone|time-consuming|labou?r-intensive|elusive|poor(ly)?|unacceptable|misleading"
    r"|falls? short|far from|at the cost of|lack(s|ed|ing)?|rarely|unable|little attention|synergy loss"
    r"|no (known|existing|single|clear|standard|publicly)|without (a )?known|not been [^.]{0,30}(studied|explored|evaluated|modeled|described))\b", _I)
# Words that only count next to a turn ("however", "despite") or in a phrase that makes them a complaint.
_WEAK = re.compile(
    r"(?<![-\w])(challeng(e|es|ing)|difficult(y|ies)?|limited|limits|restrict(s|ed|ive)|scarc(e|ity)|issues?|trade-?offs?"
    r"|sensitive to|biased|cannot|can not|(does|do|did|is|are|was|were|has|have|may|might) not|hardly|hesitate|only"
    r"|worse|lower|high (noise|cost|latency)|risks?|ignor(e|es|ed|ing)|subjective|hallucinat(e|es|ed|ions?)|heavy|burden)\b", _I)
_COMPLAINT = re.compile(
    r"\b((remains?|is|are|still|be|highly|extremely|particularly|notoriously|inherently) (\w+ )?(challenging|difficult|limited|scarce|restricted)"
    r"|(key|major|main|significant|central|critical|fundamental) (challenge|issue|difficulty|obstacle)s? (is|are|lies?|remain)"
    r"|due to (the )?(limited|scarc\w+|lack|difficult\w*|challeng\w+|high (cost|computational))"
    r"|limits? (its|their|the) |has limited|have limited)", _I)
_TURN = re.compile(r"\b(however|but|yet|although|though|despite|nevertheless|nonetheless|unfortunately|whereas|while|even though)\b", _I)
_FINDS = re.compile(r"\b(find(s|ings?)?|found|show(s|n|ed|ing)?|reveal(s|ed|ing)?|observ(e|es|ed|ing|ations?)|demonstrat(e|es|ed|ing)"
                    r"|report(s|ed)?|suggest(s|ed)?|indicat(e|es|ed|ing))\b", _I)
_ANNOUNCES = re.compile(
    r"\b(we|this (paper|work|study|article|survey|review)|our \w+)\b[^.]{0,80}?\b(propos|introduc|present|develop|address|tackl|design"
    r"|analy[sz]|discuss|review|consider|stud(y|ies)|investigat|examin|explor|assess|report success)", _I)
_OPEN = re.compile(
    r"(\b(remain(s|ed|ing)?|is|are|still)\b[^.]{0,40}\b(unclear|unknown|open (question|problem|challenge)s?|poorly understood"
    r"|not (well|fully|yet|sufficiently|clearly)[^.]{0,20}understood|under-?explored|unexplored|understudied|under-?studied"
    r"|largely (absent|open|unexplored|unknown)|an open (question|problem|challenge))\b"
    r"|\b(open (question|problem|challenge)s?|under-?explored|unexplored|understudied|poorly understood"
    r"|has not been (studied|explored|investigated)|have not been (studied|explored|investigated)|little is known)\b)", _I)
# "We discuss open problems" says a list exists, not what is open.
_LISTS = re.compile(r"\b(discuss|summari[sz]e|outline|highlight|identify|review|present|survey|conclude with)\w*\b[^.]*\b(open|future)\b", _I)
_CLAIM = re.compile(
    r"\b(we|this (paper|work|study|article|survey|review)|our (method|approach|framework|model|results?|experiments?|analysis"
    r"|findings?|evaluation|theory|algorithm|work|study))\b[^.]{0,60}?\b(propos|introduc|present|develop|show|demonstrat|prov(e|es|ide)"
    r"|establish|deriv|find|found|observ|report|achiev|outperform|improv|reduc|reveal|indicat|suggest|confirm|identif"
    r"|design|investigat|stud(y|ies)|analy[sz]|evaluat|compar|releas|argu|address|offer|build|built|construct|formulat|extend|surpass)", _I)
_RESULT = re.compile(
    r"\b(outperform(s|ed|ing)?|surpass(es|ed|ing)?|state-of-the-art (performance|results)|experiments? (show|demonstrate|on|across)"
    r"|results? (show|demonstrate|indicate|suggest|reveal)|improv(es|ed|ing) (upon|over)|achiev(es|ed|ing))\b", _I)
# A quantity the authors measured, not a year, a model name or an equation index.
_NUMBER = re.compile(
    r"(\d+(\.\d+)?\s*(\\?%|percent\b|percentage points?\b|pp\b|dB\b)"
    r"|\b\d+(\.\d+)?\s*(×|\$\\times\$|\\times|x\b|-?fold\b|times (faster|fewer|smaller|larger|more|less|higher|lower)\b)"
    r"|\b(FID|BLEU|ROUGE(-\w)?|AUC|AUROC|F1|RMSE|MAE|mAP|PSNR|SSIM|accuracy|score|perplexity|Pearson|Spearman|correlation|R2)\b"
    r"[^.;]{0,25}?\b(of|to|=|is|was|from|reaches|at)\b[^.;\d]{0,12}\d+\.\d+)", _I)
# "we avoid collapse", "without instability": the weakness is being removed, not reported.
_FIXES = re.compile(
    r"\b(overcom|address|avoid|mitigat|alleviat|reduc|eliminat|prevent|without|tackl|resolv|solv|remov|circumvent|bypass"
    r"|handl|free of|robust to|suppress|remed|minimi[sz]|bridg|fix)\w*", _I)


def _is_problem(s: str) -> bool:
    s = re.sub(r"\bnot only\b", "", s, flags=_I)  # "not only X but also Y" is praise, not a turn
    if re.match(r"(however|unfortunately|yet),? ", s, _I):
        return True  # in abstracts this opening almost always introduces a shortcoming
    strong, weak = ([m for m in pat.finditer(s) if not _FIXES.search(s[max(0, m.start() - 50):m.start()])]
                    for pat in (_STRONG, _WEAK))
    if _ANNOUNCES.search(s) and not _FINDS.search(s):
        return False  # "we present X for difficult scenes" announces work, it does not report a weakness
    if _CLAIM.search(s):
        return bool(strong and _FINDS.search(s))
    return bool(strong or (weak and _TURN.search(s)) or _COMPLAINT.search(s))


def tag(sentence: str) -> List[str]:
    s = sentence.replace("\u2019", "'")
    s = re.sub(r"n't\b", " not", s)
    tags: List[str] = []
    if _OPEN.search(s) and not _LISTS.search(s):
        tags.append("open")
    if _is_problem(s):
        tags.append("problem")
    if _CLAIM.search(s) or _RESULT.search(s):
        tags.append("claim")
    if _NUMBER.search(s):
        tags.append("number")
    return tags


def read_abstract(abstract: str) -> List[Sentence]:
    return [Sentence(text=s, tags=tag(s)) for s in split_sentences(abstract)]
