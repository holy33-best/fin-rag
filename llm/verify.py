"""Check that every figure in an answer is in the retrieved chunks, or follows from ones that are."""

import re
from dataclasses import dataclass
from itertools import permutations

from ingest.chunker import Chunk

SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
NUMBER = re.compile(
    r"(?<![\w.,-])(?P<dollar>\$\s?)?(?P<digits>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\w,]*\d)"
    r"(?:\s*(?P<percent>%|percent(?:age points?)?\b)|[\s-]*(?P<scale>thousand|million|billion|trillion)\b)?",
    re.IGNORECASE,
)
CITATION = re.compile(r"\[[^\[\]]*\]")
DATE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+\d{1,2}\b(?:,\s*\d{4}\b)?", re.IGNORECASE)
NOT_FIGURES = re.compile(r"^\s*\d{1,2}[.)]\s|[*×x]\s*100\b(?!\s*%)", re.MULTILINE)  # "1. ", "* 100"
TABLE_UNIT = re.compile(r"\bin (thousands|millions|billions|trillions)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Figure:
    text: str
    value: float  # unsigned: "(9,256)" and "down $9,256" both read as 9,256
    tolerance: float  # half a unit of the last digit shown, so 128.7 billion covers 128,695 million
    percent: bool
    scaled: bool  # the text itself says million, billion, ...
    dollar: bool


def find_figures(text: str) -> list[Figure]:
    """Figures worth checking. Citations, dates, years and names such as CET1 or 10-K are skipped."""
    text = NOT_FIGURES.sub(" ", DATE.sub(" ", CITATION.sub(" ", text)))
    figures = []
    for match in NUMBER.finditer(text):
        digits, scale = match["digits"], (match["scale"] or "").lower()
        plain = not (match["dollar"] or match["percent"] or scale)
        if plain and re.fullmatch(r"(?:19|20)\d{2}", digits):
            continue
        if plain and re.match(r"-[A-Za-z]", text[match.end():]):
            continue
        factor = SCALES.get(scale, 1.0)
        decimals = len(digits.partition(".")[2])
        figures.append(Figure(match[0].strip(), float(digits.replace(",", "")) * factor,
                              0.5 * 10 ** -decimals * factor, bool(match["percent"]), bool(scale),
                              bool(match["dollar"])))
    return figures


def _source_values(chunks: list[Chunk]) -> tuple[list[float], list[float]]:
    """(values that may be percentages, values that may be amounts) found in the chunks."""
    percents, amounts = [], []
    for chunk in chunks:
        # Tables print "128,695" under an "(in millions)" heading, which may sit in another chunk.
        units = {SCALES[unit.lower()[:-1]] for unit in TABLE_UNIT.findall(chunk.text)} or {1e6}
        for figure in find_figures(chunk.text):
            if figure.percent:
                percents.append(figure.value)
            elif figure.scaled:
                amounts.append(figure.value)
            else:
                amounts += [figure.value, *(figure.value * unit for unit in units)]
                if not figure.dollar:
                    percents.append(figure.value)  # tables often print "%" on the first row only
    return percents, amounts


def _close(figure: Figure, value: float) -> bool:
    return abs(figure.value - value) <= figure.tolerance * (1 + 1e-6) + 1e-9


def _derived(figure: Figure, known: list[Figure]) -> bool:
    """A difference, sum, percent change or share of two figures found in the sources.

    Sums cover swings such as a $9,256 million benefit turning into a $6,389 million expense.
    """
    for a, b in permutations(known, 2):
        if a.percent != b.percent:
            continue
        if figure.percent == a.percent and _close(figure, a.value - b.value):
            return True
        if not figure.percent and not a.percent and _close(figure, a.value + b.value):
            return True
        if figure.percent and not a.percent and b.value:
            share = 100 * a.value / b.value
            if _close(figure, share) or _close(figure, abs(share - 100)):
                return True
    return False


def verify_numbers(answer: str, chunks: list[Chunk]) -> dict:
    """Sort the answer's figures into found, derived and unsupported.

    This shows that a figure exists in the sources, not that it is the right one for the
    question: quoting the 2021 value for 2022 still passes.
    """
    percents, amounts = _source_values(chunks)
    figures = find_figures(answer)
    found = [f for f in figures if any(_close(f, v) for v in (percents if f.percent else amounts))]
    rest = [f for f in figures if f not in found]
    derived = [f for f in rest if _derived(f, found)]
    unsupported = [f.text for f in rest if f not in derived]
    return {"verified": not unsupported, "found": [f.text for f in found],
            "derived": [f.text for f in derived], "unsupported": unsupported}
