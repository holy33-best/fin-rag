"""Answer calculation questions: the LLM picks the figures and the operation, Python does the rest.

Small models copy figures better than they do arithmetic. Each figure must also appear in the
retrieved chunks, so an invented one leads to a refusal instead of a wrong result.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass

from ingest.chunker import Chunk
from ingest.pdf_loader import CELL_SEP
from llm.verify import SCALES, TABLE_UNIT, find_figures

NEEDS_CALCULATION = re.compile(
    r"\bby (?:how (?:much|many)|what (?:percent|percentage|amount))\b"
    r"|\bhow (?:much|many|far|fast)\b.*\b(?:more|less|fewer|higher|lower|above|below|chang\w*|increas\w*"
    r"|decreas\w*|grow|grew|fall|fell|rise|rose|add|added|exceed\w*)\b"
    r"|\bhow (?:large|big) was the (?:swing|change|increase|decrease|difference|gap)\b"
    r"|\b(?:share|proportion|fraction|percentage) of\b|\b(?:combined|sum of|difference between)\b",
    re.IGNORECASE)

_FIGURE = {
    "type": "object",
    "properties": {
        "label": {"type": "string"},
        "value": {"type": "string"},
        "kind": {"type": "string", "enum": ["dollars", "percent", "count"]},
    },
    "required": ["label", "value", "kind"],
}
SCHEMA = {
    "type": "object",
    "properties": {
        "first": _FIGURE,
        "second": _FIGURE,
        "operation": {"type": "string", "enum": ["change", "difference", "share", "sum", "not_found"]},
    },
    "required": ["first", "second", "operation"],
}

INSTRUCTIONS = """Do not calculate anything. Pick the two figures from the context that the question needs.
"label": what the figure is, with its year, e.g. "Net income 2022".
"value": the figure exactly as printed, including any $, % or parentheses, e.g. "$37,676" or "(9,256)".
"kind": dollars, percent or count (people, customers, branches).
"operation":
- "change" for a change over time: first = later year, second = earlier year.
- "difference" for how far one figure is above another: first = the figure asked about, second = what it is compared with.
- "share" for a part of a total: first = the part, second = the total.
- "sum" for a combined amount.
- "not_found" if the context lacks either figure for the company and years asked about."""

NOT_FOUND = "The context does not contain the figures needed for this calculation."
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")


@dataclass(frozen=True)
class Operand:
    label: str
    amount: float  # as printed in the row, negative if in parentheses
    decimals: int
    kind: str
    unit: str  # "", "thousand", "million", ...
    year: str  # from the table's column header, or else from the label
    chunk: Chunk

    @property
    def value(self) -> float:
        return self.amount * SCALES.get(self.unit, 1.0)


def needs_calculation(question: str) -> bool:
    return bool(NEEDS_CALCULATION.search(question))


def _unit(row: str, printed: str, kind: str, lines: list[str], index: int) -> str:
    """The figure's own unit, else the row's, else (for dollars) that of the table heading above."""
    own = re.search(rf"{re.escape(printed)}[\s-]*(thousand|million|billion|trillion)", row, re.IGNORECASE)
    if own:
        return own[1].lower()
    if kind == "percent" or "per share" in row.lower() or CELL_SEP not in row:
        return ""
    stated = TABLE_UNIT.search(row)
    if not stated and kind == "dollars":
        stated = next(filter(None, map(TABLE_UNIT.search, reversed(lines[:index]))), None)
        if not stated:
            return "million"  # the same assumption as in llm/verify.py
    return stated[1].lower()[:-1] if stated else ""


def _column_year(row: str, printed: str, lines: list[str], index: int) -> str:
    """The year in the header above the figure's column, if the table has such a header."""
    cells = row.split(CELL_SEP)
    column = next((i for i, cell in enumerate(cells) if i and printed in NUMBER.findall(cell)), None)
    if column is None:
        return ""
    for line in reversed(lines[:index]):
        names = line.split(CELL_SEP)
        if len(names) == len(cells) and all(YEAR.search(name) or not NUMBER.search(name) for name in names[1:]):
            found = YEAR.search(names[column])
            return found[0] if found else ""
    return ""


def locate(pick: dict, chunks: list[Chunk]) -> Operand | None:
    """The picked figure as it stands in the chunks, from the row that best matches its label."""
    figures = find_figures(pick["value"])
    if len(figures) != 1:
        return None
    printed = NUMBER.search(figures[0].text)[0]
    words = set(re.findall(r"[a-z]{3,}", pick["label"].lower()))
    label_year = YEAR.search(pick["label"])
    best, best_score = None, (-1, -1)
    for chunk in chunks:
        lines = chunk.text.splitlines()
        for index, row in enumerate(lines):
            if printed not in NUMBER.findall(row):
                continue
            year = _column_year(row, printed, lines, index) or (label_year[0] if label_year else "")
            score = (len(words & set(re.findall(r"[a-z]{3,}", row.lower()))),
                     int(bool(label_year) and year == label_year[0]))
            if score <= best_score:
                continue
            percent = pick["kind"] == "percent" or bool(re.search(rf"{re.escape(printed)}\s*%", row))
            kind = "percent" if percent else pick["kind"]
            amount = float(printed.replace(",", ""))
            if re.search(rf"\(\s*\$?\s*{re.escape(printed)}\s*%?\s*\)", row):
                amount = -amount
            best_score = score
            best = Operand(pick["label"].strip(), amount, len(printed.partition(".")[2]), kind,
                           _unit(row, printed, kind, lines, index), year, chunk)
    return best


def _show(amount: float, decimals: int, kind: str, unit: str) -> str:
    number = f"{abs(amount):,.{decimals}f}"
    if kind == "percent":
        return f"{number}%"
    return f"{'$' if kind == 'dollars' else ''}{number}{' ' + unit if unit else ''}"


def _describe(operand: Operand) -> str:
    label = operand.label
    if operand.year:  # trust the column header over the model
        label = YEAR.sub(operand.year, label) if YEAR.search(label) else f"{label} {operand.year}"
    shown = _show(operand.amount, operand.decimals, operand.kind, operand.unit)
    if operand.amount < 0:
        shown = f"negative {shown}"
    return f"{label}: {shown} [{operand.chunk.source}, {operand.chunk.page_number}]"


def compute(operation: str, first: Operand, second: Operand) -> str | None:
    """The answer text, or None if the operation makes no sense for these figures."""
    if (first.kind == "percent") != (second.kind == "percent"):
        return None
    if operation == "difference" and first.year and second.year and first.year != second.year:
        operation = "change"
    if operation == "change" and first.year and second.year:
        if first.year == second.year:
            return None  # both figures come from the same year
        if first.year < second.year:
            first, second = second, first
    scale = SCALES.get(first.unit, 1.0)
    decimals = max(first.decimals, second.decimals)

    def amount(value: float) -> str:
        if first.kind == "percent":
            return f"{abs(value):.{decimals}f} percentage points"
        return _show(value / scale, decimals, first.kind, first.unit)

    if operation == "share":
        if first.year != second.year or not 0 <= first.value <= second.value or not second.value:
            return None  # a part cannot exceed its total, nor come from another year
        result = f"Share: {100 * first.value / second.value:.1f}%"
    elif operation == "sum":
        result = f"Total: {amount(first.value + second.value)}"
    else:
        gap = first.value - second.value
        if operation == "change":
            result = f"{'Increase' if gap >= 0 else 'Decrease'} of {amount(gap)}"
            if first.kind != "percent" and first.value > 0 and second.value > 0:
                result += f" ({abs(100 * gap / second.value):.1f}%)"
        else:
            result = f"Difference: {amount(gap)} {'above' if gap >= 0 else 'below'}"
    return f"{result}. Based on {_describe(first)}; {_describe(second)}."


def calculate(prompt: str, chunks: list[Chunk], ask: Callable[[str, dict], str]) -> str:
    """`ask(prompt, schema)` returns the model's JSON reply."""
    try:
        plan = json.loads(ask(f"{prompt}\n\n{INSTRUCTIONS}", SCHEMA))
        operation = plan["operation"]
        picks = plan["first"], plan["second"]
        first, second = (locate(pick, chunks) for pick in picks)
    except (ValueError, KeyError, TypeError):
        return NOT_FOUND  # truncated or malformed reply
    if operation not in {"change", "difference", "share", "sum"} or not first or not second:
        return NOT_FOUND
    return compute(operation, first, second) or NOT_FOUND
