from collections import Counter
from pathlib import Path

import pytest

from eval.evaluate import DEV_SET, TEST_SET, TEST_SET_2, is_correct, load_dev_set
from ingest.pdf_loader import load_pdf

RAW = Path(__file__).parent.parent / "data" / "raw"
SETS = {path.stem: load_dev_set(path) for path in (DEV_SET, TEST_SET, TEST_SET_2)}


@pytest.mark.parametrize("name", SETS)
def test_schema(name):
    items = SETS[name]
    assert [item["id"] for item in items] == list(range(1, len(items) + 1))
    assert max(Counter(item["question"] for item in items).values()) == 1
    for item in items:
        answerable = item["type"] != "unanswerable"
        assert bool(item["reference"]) == answerable
        assert bool(item["evidence"]) == bool(item["expected"]) == answerable
        assert not answerable or is_correct(item, item["reference"])


@pytest.mark.parametrize("name", SETS)
def test_evidence_is_on_every_listed_page(name):
    [source] = {item["source"] for item in SETS[name]}
    path = RAW / source
    if not path.exists():
        pytest.skip(f"put {source} in data/raw/ to check the evidence")
    pages = {page.page_number: " ".join(page.text.split()) for page in load_pdf(path)}
    missing = [
        (item["id"], evidence["quote"], number)
        for item in SETS[name]
        for evidence in item["evidence"]
        for number in evidence["pages"]
        if evidence["quote"] not in pages.get(number, "")
    ]
    assert not missing
