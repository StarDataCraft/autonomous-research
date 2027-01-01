"""Turn a question into search concepts, and concepts into arXiv queries.

arXiv ORs bare words: `graph neural protein` matches 355,126 papers, while
`all:"graph neural network" AND all:protein` matches 286 (checked 2027-01-01).
Every clause built here is therefore fielded and joined explicitly.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from itertools import combinations
from typing import Iterable, List, Sequence, Tuple

Concept = List[str]  # alternatives for one idea, e.g. ["flow matching", "rectified flow"]

# Words that end one concept and start another.
_BREAKS = set(
    """a an the and or but vs versus than then to of in on at for with without by from as via into over under
    between within across through during after before about against among per is are was were be been being am
    do does did has have had can could may might will would should shall must it its this that these those
    there here we our you your they their he she i me my who whom whose which what when where why how if
    whether while because so not no more most less least fewer better worse best worst higher lower larger
    smaller faster slower greater lesser same different only also just even still ever
    use uses used using reduce reduces reduced reducing improve improves improved improving increase increases
    increased increasing decrease decreases affect affects affected affecting help helps helping hurt hurts
    make makes making lead leads leading cause causes causing explain explains predict predicts enable enables
    compare compares compared comparing beat beats outperform outperforms work works depend depends need needs
    allow allows achieve achieves require requires remain remains become becomes perform performs prevent
    prevents get gets give gives show shows scale scales generalize generalizes transfer transfers
    always never often sometimes really actually truly inflate inflates inflated boost boosts boosted enhance enhances
    enhanced hinder hinders limit limits drive drives determine determines influence influences impact impacts mitigate
    mitigates mitigating solve solves solving address addresses detect detects detecting learn learns capture captures
    replace replaces speed speeds slow slows stabilize stabilizes destabilize correlate correlates contribute contributes
    produce produces generate generates benefit benefits support supports rely relies lower raise raises match matches
    exceed exceeds degrade degrades tell distinguish measure measures trust want know see""".split()
)
# Words too generic to search on, trimmed from either end of a concept.
_GENERIC = set(
    """new novel recent current existing good bad high low big small many much some any each every all other such
    very effect effects impact impacts influence role relationship difference differences approach approaches
    method methods technique techniques paper papers study studies research result results problem problems
    question way ways thing things kind type types case cases use based performance""".split()
)
_KEEP_LEADING = {"small", "low", "high", "big"}  # fine when followed by a content word
# "small batch stability" is two ideas: a setting and the property measured in it.
_PROPERTIES = set(
    """stability variance efficiency robustness accuracy quality cost speed convergence diversity bias latency safety
    fairness calibration reliability generalization generalisation consistency reproducibility interpretability
    privacy throughput scalability faithfulness""".split())

# Chinese terms people actually type, longest match first. Extend freely.
GLOSSARY = {
    "流匹配": "flow matching", "整流流": "rectified flow", "扩散模型": "diffusion model", "扩散": "diffusion",
    "生成模型": "generative model", "大语言模型": "large language model", "大模型": "large language model",
    "语言模型": "language model", "多模态": "multimodal", "视觉语言模型": "vision language model",
    "检索增强生成": "retrieval augmented generation", "检索增强": "retrieval augmented", "幻觉": "hallucination",
    "思维链": "chain of thought", "推理": "reasoning", "智能体": "agent", "多智能体": "multi agent",
    "提示词": "prompt", "上下文学习": "in context learning", "微调": "fine tuning", "预训练": "pretraining",
    "对齐": "alignment", "强化学习": "reinforcement learning", "奖励模型": "reward model",
    "模仿学习": "imitation learning", "世界模型": "world model", "图神经网络": "graph neural network",
    "神经网络": "neural network", "卷积神经网络": "convolutional neural network", "注意力机制": "attention mechanism",
    "注意力": "attention", "变换器": "transformer", "状态空间模型": "state space model",
    "混合专家": "mixture of experts", "知识蒸馏": "knowledge distillation", "蒸馏": "distillation",
    "量化": "quantization", "剪枝": "pruning", "稀疏": "sparse", "小批量": "small batch", "批大小": "batch size",
    "批量大小": "batch size", "梯度方差": "gradient variance", "方差": "variance", "稳定性": "stability",
    "收敛": "convergence", "泛化": "generalization", "过拟合": "overfitting", "鲁棒性": "robustness",
    "分布偏移": "distribution shift", "分布外": "out of distribution", "不确定性": "uncertainty",
    "校准": "calibration", "可解释性": "interpretability", "因果推断": "causal inference", "因果": "causal",
    "公平性": "fairness", "隐私": "privacy", "差分隐私": "differential privacy", "联邦学习": "federated learning",
    "持续学习": "continual learning", "灾难性遗忘": "catastrophic forgetting", "迁移学习": "transfer learning",
    "元学习": "meta learning", "自监督": "self supervised", "对比学习": "contrastive learning",
    "半监督": "semi supervised", "主动学习": "active learning", "异常检测": "anomaly detection",
    "时间序列": "time series", "推荐系统": "recommender system", "目标检测": "object detection",
    "图像分割": "image segmentation", "图像生成": "image generation", "视频生成": "video generation",
    "语音识别": "speech recognition", "机器翻译": "machine translation", "代码生成": "code generation",
    "问答": "question answering", "情感分析": "sentiment analysis", "音乐生成": "music generation",
    "机器人": "robot", "自动驾驶": "autonomous driving", "蛋白质结构": "protein structure",
    "蛋白质": "protein", "药物发现": "drug discovery", "分子生成": "molecule generation", "基因": "gene",
    "医学影像": "medical imaging", "天气预报": "weather forecasting", "气候": "climate",
    "量子计算": "quantum computing", "优化器": "optimizer", "学习率": "learning rate", "损失函数": "loss function",
    "数据增强": "data augmentation", "合成数据": "synthetic data", "基准": "benchmark", "评估": "evaluation",
    "数据污染": "data contamination", "彗星": "comet", "进化": "evolution", "人工生命": "artificial life",
}


def has_cjk(text: str) -> bool:
    return bool(re.search(r"[\u3400-\u9fff]", text or ""))


def words(text: str) -> List[str]:
    """Lower-case words; hyphens split, as they do in arXiv's index."""
    return re.findall(r"[a-z0-9]+(?:\+\+|\+)?", (text or "").lower())


def stem(word: str) -> str:
    """Plural folding only. Enough to match how arXiv treats `networks`."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("sses", "xes", "ches", "shes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _trim(toks: List[str]) -> List[str]:
    while toks and toks[-1] in _GENERIC:
        toks = toks[:-1]
    while toks and toks[0] in _GENERIC and not (toks[0] in _KEEP_LEADING and len(toks) > 1):
        toks = toks[1:]
    return toks


def _split_property(phrase: str) -> List[str]:
    toks = phrase.split()
    if len(toks) > 2 and toks[-1] in _PROPERTIES:
        return [" ".join(toks[:-1]), toks[-1]]
    return [phrase]


def extract_concepts(question: str, limit: int = 5) -> List[Concept]:
    """Noun-phrase-like chunks from an English question, glossary terms from a Chinese one."""
    found: List[str] = []
    if has_cjk(question):
        rest = question
        hits: List[Tuple[int, str]] = []
        for zh in sorted(GLOSSARY, key=len, reverse=True):
            at = rest.find(zh)
            if at >= 0:
                hits.append((at, GLOSSARY[zh]))
                rest = rest.replace(zh, "\0" * len(zh))
        latin = [(m.start(), m.group().lower()) for m in re.finditer(r"[A-Za-z][A-Za-z0-9+\- ]{1,}", rest)]
        for at, chunk in sorted(hits + latin):
            toks = _trim([w for w in words(chunk) if w not in _BREAKS])
            if toks:
                found.append(" ".join(toks))
    else:
        for part in re.split(r"[^\w\s+\-']+|_", question):
            chunk: List[str] = []
            for raw in part.split() + ["the"]:  # the sentinel flushes the last chunk
                low = raw.lower().strip("'")
                if low in _BREAKS:
                    toks = _trim(chunk)
                    if toks and not (len(toks) == 1 and (toks[0].isdigit() or len(toks[0]) < 2)):
                        found.append(" ".join(toks[:4]))
                    chunk = []
                else:
                    chunk += words(low)
    out: List[Concept] = []
    seen = set()
    for phrase in [part for whole in found for part in _split_property(whole)]:
        key = " ".join(map(stem, words(phrase)))
        if key not in seen:
            seen.add(key)
            out.append([phrase])
    return out[:limit]


def parse_concepts(text: str, limit: int = 6) -> List[Concept]:
    """Read the editable field: commas separate concepts, `|` separates alternatives."""
    out: List[Concept] = []
    for chunk in re.split(r"[,，;；\n]+", text or ""):
        alts = []
        for alt in re.split(r"[|｜]", chunk):
            phrase = " ".join(words(alt))
            if phrase and phrase not in alts:
                alts.append(phrase)
        if alts and alts not in out:
            out.append(alts)
    return out[:limit]


def format_concepts(concepts: Iterable[Concept]) -> str:
    return ", ".join(" | ".join(c) for c in concepts)


@dataclass(frozen=True)
class Dialect:
    """How one library spells a query. Everything else in the engine is library-agnostic."""

    title: str  # field name for the title
    abstract: str  # field name for the abstract
    not_op: str  # how "but not" is spelled
    date_field: str
    lo: str  # start of a date window, as a format string
    hi: str
    always: str = ""  # ANDed into every query this library is sent
    categories: bool = False  # understands subject categories

    def phrase(self, text: str) -> str:
        return f'{self.title}:"{text}" OR {self.abstract}:"{text}"'

    def words(self, text: str) -> str:
        return "(" + " AND ".join(f"{self.abstract}:{w}" for w in text.split()) + ")"

    def in_abstract(self, text: str) -> str:
        return f'{self.abstract}:"{text}"'

    def window(self, start: date, end: date) -> str:
        return f"{self.date_field}:[{self.lo.format(start)} TO {self.hi.format(end)}]"

    def but_not(self, keep: str, drop: str) -> str:
        return f"{keep} {self.not_op} {drop}"

    def finish(self, query: str) -> str:
        return f"({query}) AND {self.always}" if self.always else query


ARXIV = Dialect("ti", "abs", "ANDNOT", "submittedDate", "{:%Y%m%d}0000", "{:%Y%m%d}2359", categories=True)
# Europe PMC indexes records with no abstract; they cannot be read, so they are never counted either.
EUROPEPMC = Dialect("TITLE", "ABSTRACT", "NOT", "FIRST_PDATE", "{:%Y-%m-%d}", "{:%Y-%m-%d}", always="HAS_ABSTRACT:Y")


def clause(concept: Concept, loose: bool, d: Dialect = ARXIV) -> str:
    """One concept as a query clause. `loose` also accepts the words apart from each other."""
    parts = []
    for phrase in concept:
        parts.append(d.phrase(phrase))
        if loose and len(phrase.split()) > 1:
            parts.append(d.words(phrase))
    return "(" + " OR ".join(parts) + ")"


def _scope(categories: Sequence[str], since: int | None, d: Dialect) -> str:
    extra = ""
    if categories and d.categories:
        extra += " AND (" + " OR ".join(f"cat:{c}" for c in categories) + ")"
    if since:
        extra += " AND " + d.window(date(since, 1, 1), date(2099, 12, 31))
    return extra


def plan_queries(concepts: Sequence[Concept], categories: Sequence[str] = (), since: int | None = None,
                 limit: int = 6, d: Dialect = ARXIV) -> List[str]:
    """All concepts together, then pairs led by the first concept, then single concepts.

    Four or more concepts almost never share one abstract, so that query is skipped.
    """
    if not concepts:
        return []
    scope = _scope(categories, since, d)
    plans = [" AND ".join(clause(c, True, d) for c in concepts)] if 1 < len(concepts) < 4 else []
    if len(concepts) > 2:
        plans += [f"{clause(a, True, d)} AND {clause(b, True, d)}" for a, b in combinations(concepts, 2)]
    plans = plans[: limit - 1] if len(concepts) > 1 else plans
    plans += [clause(c, loose=False, d=d) for c in concepts]
    return [p + scope for p in dict.fromkeys(plans)][:limit]


def pair_query(a: Concept, b: Concept, d: Dialect = ARXIV) -> str:
    return f"{clause(a, True, d)} AND {clause(b, True, d)}"


def mentions(text: str, concept: Concept, window: int = 4) -> bool:
    """True if any alternative occurs in one sentence, its words at most `window` extra words apart."""
    for sent in re.split(r"(?<=[.!?])\s+", text):
        toks = [stem(w) for w in words(sent)]
        for phrase in concept:
            need = [stem(w) for w in phrase.split()]
            if len(need) == 1:
                if need[0] in toks:
                    return True
                continue
            span = len(need) + window
            for i, tok in enumerate(toks):
                if tok in need:
                    near = toks[i:i + span]
                    if all(near.count(w) >= need.count(w) for w in need):
                        return True
    return False


def relax(concept: Concept) -> Concept:
    """Add neighbouring word pairs for a phrase nobody uses verbatim."""
    out = list(concept)
    for phrase in concept:
        toks = phrase.split()
        if len(toks) > 2:
            out += [p for p in (" ".join(toks[i:i + 2]) for i in range(len(toks) - 1)) if p not in out]
    return out
