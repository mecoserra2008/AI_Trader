"""Text side of the FOMC presser baselines: transcript parsing and lexicon scores.

Official transcripts (federalreserve.gov FOMCpresconfYYYYMMDD.pdf) are parsed into speaker turns. The Chair's first
turn is the opening statement; later Chair turns are Q&A answers. Lexicons are short and documented here so the live
pipeline can reproduce the exact scores:

- ``hawk_text`` = (H - D) / max(H + D, 1) over hawkish / dovish stems (policy-direction words and inflation /
  activity direction words, in the spirit of Apel, Blix Grimaldi & Hull 2022). Range [-1, 1], + = hawkish.
- ``tone_text`` = (P - N) / max(P + N, 1) over a short Loughran-McDonald-style positive / negative list.
- ``uncert_rate`` = uncertainty words per 100 words (subset of the Loughran-McDonald uncertainty list).
- ``hedge_rate`` = hedging phrases per 100 words ("I think", "sort of", "you know", ...).
- ``disfluency_rate`` = immediate word repetitions per 100 words ("and, and, and" counts 2). Fed transcripts keep these.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

HAWK = [
    r"tighten\w*", r"rais(e|es|ed|ing)", r"hik(e|es|ed|ing)", r"restrictive", r"vigilan\w*", r"overheat\w*",
    r"upside risks?", r"inflation(ary)? pressures?", r"elevated", r"persistent", r"sticky", r"accelerat\w*",
    r"higher inflation", r"inflation (is |remains |has been )?(too )?high", r"price stability", r"firm(ly|er)?",
    r"strong(er)?", r"robust", r"resilien\w*", r"tight labor", r"wage pressures?", r"shrink\w*", r"run-?off",
    r"above (our |the )?(2 percent|target)", r"not (yet )?(done|there)", r"premature",
]
DOVE = [
    r"cut(s|ting)?", r"lower(ing)? (rates|the (target|policy) rate)", r"eas(e|es|ed|ing)", r"accommodat\w*",
    r"downside risks?", r"slow(ing|ed|er|down)?", r"weak(en|ening|er|ness)?", r"soft(en|ening|er|ness)?",
    r"cool(ing|ed)", r"moderat(e|ed|ing|ion)", r"disinflation\w*", r"unemployment (rate )?(has )?(ris(e|en|ing)|went up)",
    r"job losses", r"layoffs?", r"support (the )?(economy|employment|labor market)", r"patien(t|ce)", r"productivity",
    r"neutral", r"room to", r"below (our |the )?(2 percent|target)", r"deteriorat\w*",
]
POS = [r"good", r"strong", r"improv\w*", r"progress", r"confiden\w*", r"benefit\w*", r"gain(s|ed)?", r"healthy",
       r"solid", r"success\w*", r"positive", r"stabl\w*", r"effective\w*", r"optimis\w*", r"honou?r\w*", r"pleased"]
NEG = [r"bad", r"weak\w*", r"declin\w*", r"loss(es)?", r"risks?", r"concern\w*", r"difficult\w*", r"problem\w*",
       r"negative", r"worr\w*", r"stress\w*", r"shocks?", r"volatil\w*", r"deteriorat\w*", r"crisis", r"pain\w*",
       r"challeng\w*", r"fail\w*", r"tariff\w*", r"unfortunate\w*", r"adverse\w*"]
UNCERT = [r"uncertain\w*", r"may", r"might", r"could", r"perhaps", r"possibl[ey]", r"depend\w*", r"unclear", r"maybe",
          r"approximate\w*", r"roughly", r"appear\w*", r"seem\w*", r"assum\w*", r"probabl[ey]", r"likely", r"unlikely",
          r"tentative\w*", r"unknown", r"variab\w*", r"fluctuat\w*", r"suggest\w*", r"unpredictab\w*"]
HEDGE = [r"i think", r"sort of", r"kind of", r"you know", r"i guess", r"i'd say", r"to some extent", r"i would say",
         r"in a sense", r"more or less", r"frankly", r"i suppose", r"if you will", r"so to speak"]


def _rx(terms: list[str]) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(terms) + r")\b", re.IGNORECASE)


RX = {k: _rx(v) for k, v in {"hawk": HAWK, "dove": DOVE, "pos": POS, "neg": NEG, "unc": UNCERT, "hedge": HEDGE}.items()}
WORD = re.compile(r"[A-Za-z][A-Za-z'’\-]*|\d[\d.,]*")
SPEAKER = re.compile(r"(?m)^((?:CHAIRMAN|CHAIR|[A-Z][A-Z'’-]+)(?: [A-Z][A-Z.'’-]+){1,3})\.\s{1,3}")
HEADER = re.compile(r"(?m)^\s*(?:[A-Z][a-z]+ \d{1,2}, \d{4}\s+Chair(?:man)? \w+[’']s Press Conference\s+\w+\s*|Page \d+ of \d+\s*)$")


def lex_scores(text: str) -> dict:
    words = WORD.findall(text)
    n = len(words)
    c = {k: len(r.findall(text)) for k, r in RX.items()}
    low = [w.lower().strip(",.") for w in words]
    rep = sum(1 for a, b in zip(low, low[1:]) if a == b and a.isalpha())
    per100 = 100.0 / max(n, 1)
    return {
        "n_words": n,
        "hawk_text": (c["hawk"] - c["dove"]) / max(c["hawk"] + c["dove"], 1),
        "tone_text": (c["pos"] - c["neg"]) / max(c["pos"] + c["neg"], 1),
        "uncert_rate": c["unc"] * per100,
        "hedge_rate": c["hedge"] * per100,
        "disfluency_rate": rep * per100,
    }


@dataclass
class Turn:
    speaker: str
    text: str


def parse_transcript(raw: str) -> list[Turn]:
    raw = HEADER.sub("", raw)
    raw = re.sub(r"(?m)^\s*Transcript of Chair(?:man)? \w+[’']s Press Conference\s*\n\s*[A-Z][a-z]+ \d{1,2}, \d{4}\s*$", "", raw)
    marks = list(SPEAKER.finditer(raw))
    turns = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(raw)
        body = " ".join(raw[m.end():end].split())
        turns.append(Turn(m.group(1).strip(), body))
    return turns


def chair_parts(turns: list[Turn]) -> tuple[str, list[str], list[str]]:
    """Returns (chair_label, [opening], [answers]) and the reporters' questions are dropped."""
    chair = next(t.speaker for t in turns if t.speaker.startswith("CHAIR"))
    ch = [t.text for t in turns if t.speaker == chair]
    return chair, ch[:1], ch[1:]


def chunks(text: str, n_words: int = 75) -> list[str]:
    """Pseudo-windows of ~30 s of speech (75 words at 150 wpm) so text-feature dispersion matches live windows."""
    w = text.split()
    out = [" ".join(w[i:i + n_words]) for i in range(0, len(w), n_words)]
    if len(out) > 1 and len(out[-1].split()) < n_words // 3:
        tail = out.pop()
        out[-1] = out[-1] + " " + tail
    return out
