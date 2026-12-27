import pymupdf

from ingest.chunker import chunk_pages
from ingest.pdf_loader import Page, load_pdf

COLUMNS = [300, 370, 440, 510]


def text_of(tmp_path, fragments):
    with pymupdf.open() as doc:
        page = doc.new_page()
        for x, y, text in fragments:
            page.insert_text((x, y), text, fontsize=8)
        doc.save(tmp_path / "a.pdf")
    return load_pdf(tmp_path / "a.pdf")[0].text.splitlines()


def row(y, label, *values, columns=COLUMNS):
    return [(50, y, label), *((x, y, value) for x, value in zip(columns, values))]


def test_stacked_and_spanning_headers_become_one_row(tmp_path):
    lines = text_of(tmp_path, [
        (325, 60, "Standardized"), (465, 60, "Advanced"),
        (50, 80, "(in millions)"),
        *((x, 70, name) for x, name in zip(COLUMNS, ["JPM", "JPM", "JPM", "JPM"])),
        *((x, 80, name) for x, name in zip(COLUMNS, ["Group", "Bank", "Group", "Bank"])),
        (50, 95, "Capital metrics:"),
        *row(110, "CET1 capital", "218", "269", "218", "269"),
        *row(125, "CET1 ratio", "13.2 %", "16.9 %", "13.6 %", "18.3 %"),
    ])
    assert lines == [
        "(in millions) | Standardized JPM Group | Standardized JPM Bank | Advanced JPM Group | Advanced JPM Bank",
        "Capital metrics:",
        "CET1 capital | 218 | 269 | 218 | 269",
        "CET1 ratio | 13.2 % | 16.9 % | 13.6 % | 18.3 %",
    ]


def test_prose_above_a_table_is_left_alone(tmp_path):
    prose = "This paragraph is long enough to be ordinary text, not part of a table header."
    lines = text_of(tmp_path, [
        (50, 60, prose), *row(80, "December 31,", "2022", "2021"), *row(95, "Loans", "10", "20")])
    assert lines == [prose, "December 31, | 2022 | 2021", "Loans | 10 | 20"]


def test_headers_are_kept_as_they_are_when_a_column_has_no_name(tmp_path):
    lines = text_of(tmp_path, [
        (50, 60, "(in millions)"), (300, 60, "2022"), *row(80, "Loans", "10", "20", "30")])
    assert lines == ["(in millions) | 2022", "Loans | 10 | 20 | 30"]


def test_glued_values_are_not_read_as_a_header(tmp_path):
    lines = text_of(tmp_path, [
        *row(60, "December 31,", "2022", "2021"),
        (50, 75, "Leases"), (300, 75, "$12,302 $17,553"),
        *row(90, "Loans", "10", "20")])
    assert lines[0] == "December 31, | 2022 | 2021" and lines[-1] == "Loans | 10 | 20"
    assert not any("2022 $12,302" in line for line in lines)


def test_named_columns_are_repeated_in_later_chunks():
    header = "(in millions) | Group | Bank"
    rows = [f"Item {i} | 1,{i:03d} | 2,{i:03d}" for i in range(30)]
    chunks = chunk_pages([Page("a.pdf", 1, "\n".join([header, *rows]))], chunk_size=80, overlap=15)
    assert len(chunks) > 2 and all(c.text.startswith(header) for c in chunks)
