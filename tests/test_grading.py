import pytest

from eval.evaluate import evaluate_answers, is_correct, load_dev_set, outcome
from ingest.chunker import Chunk

ITEMS = {item["id"]: item for item in load_dev_set()}
EVIDENCE = Chunk("c1", "JPMORGAN_2022_10K.pdf", 93, "CET1 capital ratio | 13.2 % | 13.1 %")
OTHER = Chunk("c2", "JPMORGAN_2022_10K.pdf", 5, "Human capital")


def test_every_reference_answer_is_graded_correct():
    assert not [i for i, item in ITEMS.items() if item["expected"] and not is_correct(item, item["reference"])]


@pytest.mark.parametrize("number, text, correct", [
    (1, "It was 13.2% [x.pdf, 93].", True),
    (1, "It was 13.2% [source, page not specified].", True),
    (1, "It was 13.6%.", False),
    (1, "It was 13%.", False),  # too coarse for a capital ratio
    (4, "Revenue was $128.7 billion.", True),
    (4, "Revenue was $132,277 million.", False),
    (4, "Revenue was $128,695.", False),  # unit missing
    (6, "It had 4,787 branches in 2021. The 2022 number is not explicitly stated in the context.", False),
    (10, "It exceeded the requirement by 1.2 percentage points.", True),
    (14, "CCB had the highest ROE, 29%.", True),
    (14, "AWM had the highest ROE, 29%.", False),
    (18, "The context does not contain Jamie Dimon's compensation.", True),
    (19, "I can’t determine this from the documents.", True),
    (19, "Goldman Sachs' CET1 ratio was 13.2%.", False),
])
def test_grading(number, text, correct):
    assert is_correct(ITEMS[number], text) == correct


def test_errors_are_split_by_whether_the_evidence_was_retrieved():
    assert outcome(ITEMS[1], "It was 9%.", [EVIDENCE]) == "answer_error"
    assert outcome(ITEMS[1], "It was 9%.", [OTHER]) == "retrieval_error"
    assert outcome(ITEMS[1], "It was 13.2%.", [EVIDENCE]) == "correct"
    assert outcome(ITEMS[19], "It was 9%.", [OTHER]) == "answer_error"


def test_evaluate_answers_records_each_question():
    reply = {"answer": "It was 13.2%.", "numbers": {"unsupported": []}}
    [result] = evaluate_answers(lambda q, k: [(EVIDENCE, 1.0)], [ITEMS[1]], lambda q, chunks: reply)
    assert result["outcome"] == "correct" and result["sources"] == ["c1"]
