import pymupdf
import pytest

from ingest.chunker import chunk_pages, estimate_tokens
from ingest.pdf_loader import Page, load_folder, load_pdf, page_sections

HEADER = "Year ended December 31, | 2022 | 2021"


def write_pdf(path, *pages):
    """Each page is a list of (x, y, text) fragments."""
    with pymupdf.open() as doc:
        for fragments in pages:
            page = doc.new_page()
            for x, y, text in fragments:
                page.insert_text((x, y), text, fontsize=9)
        doc.save(path)


def test_table_cells_become_one_row(tmp_path):
    write_pdf(tmp_path / "a.pdf", [
        (50, 60, "Year ended December 31,"), (400, 60, "2022"), (480, 60, "2021"),
        (50, 75, "Net income"), (385, 75, "$"), (400, 75, "37,676"), (465, 75, "$"), (480, 75, "48,334"),
        (50, 90, "Provision"), (400, 90, "6,389"), (480, 90, "(9,256)"),
    ])
    [page] = load_pdf(tmp_path / "a.pdf")
    assert page.text.splitlines() == [
        HEADER, "Net income | $37,676 | $48,334", "Provision | 6,389 | (9,256)"]


def test_tightly_spaced_values_stay_separate(tmp_path):
    write_pdf(tmp_path / "a.pdf", [(50, 60, "Cash"), (400, 60, "$27.7"), (424, 60, "$26.4")])
    assert load_pdf(tmp_path / "a.pdf")[0].text == "Cash | $27.7 | $26.4"


def test_two_columns_are_not_interleaved(tmp_path):
    write_pdf(tmp_path / "a.pdf", [
        (50, 60, "left one"), (50, 75, "left two"), (320, 60, "right one"), (320, 75, "right two")])
    assert load_pdf(tmp_path / "a.pdf")[0].text.splitlines() == [
        "left one", "left two", "right one", "right two"]


def test_blank_pages_are_skipped_but_numbering_is_kept(tmp_path):
    write_pdf(tmp_path / "b.pdf", [(50, 60, "first")], [], [(50, 60, "third")])
    write_pdf(tmp_path / "a.PDF", [(50, 60, "other")])
    (tmp_path / "notes.txt").write_text("ignored")
    assert [(p.source, p.page_number) for p in load_folder(tmp_path)] == [
        ("a.PDF", 1), ("b.pdf", 1), ("b.pdf", 3)]


def test_chunks_fit_budget_and_lose_nothing():
    lines = [f"Sentence number {i} about capital and liquidity." for i in range(60)]
    lines.append("word " * 400)  # one line far over the budget
    chunks = chunk_pages([Page("a.pdf", 7, "\n".join(lines))], chunk_size=80, overlap=20)
    assert all(estimate_tokens(c.text) <= 80 for c in chunks)
    assert all(any(line in c.text for c in chunks) for line in lines[:-1])
    assert sum(c.text.count("word") for c in chunks) >= 400
    assert chunks[1].text.splitlines()[0] in chunks[0].text.splitlines()  # overlap
    assert {c.page_number for c in chunks} == {7}
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_continued_table_repeats_year_header():
    rows = [f"Line item {i} | 1,{i:03d} | 2,{i:03d}" for i in range(30)]
    chunks = chunk_pages([Page("a.pdf", 1, "\n".join([HEADER, *rows]))], chunk_size=80, overlap=15)
    assert len(chunks) > 2
    assert all(c.text.startswith(HEADER) for c in chunks)
    assert all(estimate_tokens(c.text) <= 80 for c in chunks)


def test_header_is_not_applied_to_another_table():
    prose = [f"Paragraph line {i} after the table." for i in range(12)]
    other = [f"Country {i} | 5.{i} | 6.{i}" for i in range(20)]
    wide = [f"Country {i} | 5.{i} | 6.{i} | 7.{i}" for i in range(20)]
    for lines in ([HEADER, "Net income | 1 | 2", *prose, *other], [HEADER, *wide]):
        chunks = chunk_pages([Page("a.pdf", 1, "\n".join(lines))], chunk_size=80, overlap=15)
        assert sum(HEADER in c.text for c in chunks) == 1


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_pages([], chunk_size=50, overlap=50)


def test_sections_come_from_the_bookmarks():
    toc = [[1, "Results:", 2], [2, "Consumer  Banking", 2], [2, "Commercial Banking", 4],
           [1, "Note 1", 5], [1, "Note 2", 5]]
    assert page_sections(toc, 6) == {
        1: "", 2: "Consumer Banking", 3: "Consumer Banking", 4: "Commercial Banking",
        5: "Note 1; Note 2", 6: "Note 2"}
    assert page_sections([], 1) == {1: ""}


def test_section_is_searchable_and_fits_the_budget():
    lines = [f"Line {i} about branches" for i in range(60)]
    chunks = chunk_pages([Page("a.pdf", 1, "\n".join(lines), "Consumer Banking")], chunk_size=80, overlap=15)
    assert len(chunks) > 1
    for chunk in chunks:
        assert "Consumer Banking" not in chunk.text
        assert chunk.search_text.startswith("Consumer Banking\n")
        assert estimate_tokens(chunk.search_text) <= 80
