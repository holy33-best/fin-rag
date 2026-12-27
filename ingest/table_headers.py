"""Rebuild multi-line, spanning table headers as one row, using positions on the page.

    Basel III Standardized            |  Basel III Advanced
    JPMorgan     | JPMorgan           |  JPMorgan     | JPMorgan
    Chase & Co.  | Chase Bank, N.A.   |  Chase & Co.  | Chase Bank, N.A.

becomes "... | Basel III Standardized JPMorgan Chase & Co. | Basel III Standardized
JPMorgan Chase Bank, N.A. | ...", so that every value column carries its full name.
"""

import re

Box = tuple[float, float, float, float]
Cell = tuple[str, Box]
Row = list[Cell]

VALUE = re.compile(r"[$(\s]*(?:\d[\d.,]*|—|–|NM|NA)[)%\s]*(?:\([a-z]\)\s*)*")
GLUED_VALUES = re.compile(r"(?:[$(\s]*(?:\d[\d.,]*|—)[)%\s]*){2,}")
AMOUNT = re.compile(r"\$\s*\(?\d|\d,\d{3}")
YEAR = re.compile(r"(?:19|20)\d{2}(?:\s*\([a-z]\))*")
MAX_HEADER_HEIGHT = 110  # points above the first data row
MAX_PROSE_WIDTH = 200
MAX_HEADER_CHARS = 480  # a longer header would crowd the rows out of a chunk


def is_value(text: str) -> bool:
    """A figure, or several that the PDF glued together ("$27.7 $26.4"), but not a year."""
    if YEAR.fullmatch(text):
        return False
    return bool(VALUE.fullmatch(text) or GLUED_VALUES.fullmatch(text))


def _is_data(row: Row) -> bool:
    return any(is_value(text) for text, _ in row[1:])


def _center(box: Box) -> float:
    return (box[0] + box[2]) / 2


def _center_y(box: Box) -> float:
    return (box[1] + box[3]) / 2


def _assign(cells: Row, columns: list[Box]) -> list[list[int]]:
    """Which columns each header cell names: one, or several for a spanning header."""
    centers = [_center(column) for column in columns]
    spacing = min((b - a for a, b in zip(centers, centers[1:])), default=60)
    n, m = len(columns), len(cells)
    if n % m == 0:
        size = n // m
        groups = [list(range(i * size, (i + 1) * size)) for i in range(m)]
        middles = [sum(centers[i] for i in group) / size for group in groups]
        off_span = [abs(_center(box) - middle) for (_, box), middle in zip(cells, middles)]
        off_column = [min(abs(_center(box) - c) for c in centers) for _, box in cells]
        if max(off_span) < 0.75 * spacing and sum(off_span) <= sum(off_column) + 3 * m:
            return groups
    result = []
    for _, box in cells:
        covered = [i for i, center in enumerate(centers) if box[0] - 2 <= center <= box[2] + 2]
        nearest = min(range(n), key=lambda i: abs(centers[i] - _center(box)))
        result.append(covered or [nearest])
    return result


def _name_columns(header: Row, columns: list[Box]) -> list[str]:
    """Stack the header cells over each column, from top to bottom."""
    names: list[list[str]] = [[] for _ in columns]
    remaining = sorted(header, key=lambda cell: cell[1][1])
    while remaining:
        middle = _center_y(remaining[0][1])
        level = sorted((c for c in remaining if c[1][1] < middle), key=lambda c: c[1][0])
        remaining = [c for c in remaining if c[1][1] >= middle]
        for (text, _), targets in zip(level, _assign(level, columns)):
            for i in targets:
                names[i].append(text)
    return [" ".join(name) for name in names]


def _build(block: list[Row], data: list[Row]) -> list[Row] | None:
    """The block with its header cells merged into one row, or None if there is no clear header."""
    # Some PDFs glue several values into one cell; such rows do not show where the columns are.
    clean = [row for row in data if len(row) > 1 and all(VALUE.fullmatch(text) for text, _ in row[1:])]
    if not clean:
        return None
    reference = max(clean, key=len)
    label_box, columns = reference[0][1], [box for _, box in reference[1:]]

    def names_a_column(cell: Cell) -> bool:
        return _center(cell[1]) > columns[0][0] - 45 and cell[1][0] > label_box[0] + 20

    header = [cell for row in block for cell in row if names_a_column(cell)]
    if not header or any(AMOUNT.search(text) for text, _ in header):
        return None  # no header, or glued values that only look like one
    names = _name_columns(header, columns)
    if not all(names):
        return None  # a column without a name means the layout was misread

    top = min(box[1] for _, box in header) - 12
    bottom = max(box[3] for _, box in header) - 3
    before, label, after = [], [], []
    for row in block:
        rest = [cell for cell in row if not names_a_column(cell)]
        if not rest:
            continue
        y = rest[0][1][1]
        if y < top:
            before.append(rest)
        elif y < bottom:
            label += [text for text, _ in rest]
        else:
            after.append(rest)  # a section label between the header and the data
    merged = [(" ".join(label) or "Columns", label_box), *zip(names, columns)]
    if sum(len(text) + 3 for text, _ in merged) > MAX_HEADER_CHARS:
        return None
    return [*before, merged, *after]


def merge_headers(rows: list[Row]) -> list[Row]:
    result: list[Row] = []
    for i, row in enumerate(rows):
        if _is_data(row):
            block: list[Row] = []
            for previous in reversed(result):
                box = previous[0][1]
                prose = (len(previous) == 1 and box[2] - box[0] > MAX_PROSE_WIDTH
                         and "(in " not in previous[0][0])
                if _is_data(previous) or prose or not 0 <= row[0][1][1] - box[1] <= MAX_HEADER_HEIGHT:
                    break
                block.insert(0, previous)
            merged = _build(block, rows[i:i + 8]) if block else None
            if merged:
                result[len(result) - len(block):] = merged
        result.append(row)
    return result
