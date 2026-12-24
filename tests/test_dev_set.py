from collections import Counter
from pathlib import Path

import pytest

from eval.evaluate import load_dev_set
from ingest.pdf_loader import load_pdf

RAW = Path(__file__).parent.parent / "data" / "raw"
ITEMS = load_dev_set()


def test_schema():
    assert [item["id"] for item in ITEMS] == list(range(1, len(ITEMS) + 1))
    assert max(Counter(item["question"] for item in ITEMS).values()) == 1
    for item in ITEMS:
        answerable = item["type"] != "unanswerable"
        assert bool(item["reference"]) == answerable
        assert bool(item["evidence"]) == answerable


@pytest.mark.parametrize("source", sorted({item["source"] for item in ITEMS}))
def test_evidence_is_on_every_listed_page(source):
    path = RAW / source
    if not path.exists():
        pytest.skip(f"put {source} in data/raw/ to check the evidence")
    pages = {page.page_number: " ".join(page.text.split()) for page in load_pdf(path)}
    missing = [
        (item["id"], evidence["quote"], number)
        for item in ITEMS if item["source"] == source
        for evidence in item["evidence"]
        for number in evidence["pages"]
        if evidence["quote"] not in pages.get(number, "")
    ]
    assert not missing
