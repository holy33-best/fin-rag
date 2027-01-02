import sys
from types import SimpleNamespace

import pytest

from ingest.chunker import Chunk
from llm.answer import MAX_ANSWER_TOKENS, answer
from llm.verify import find_figures, verify_numbers


def chunks(text):
    return [Chunk("c1", "a.pdf", 1, text)]


TABLE = chunks(
    "Year ended December 31, (in millions) | 2022 | 2021\n"
    "Total net revenue | $128,695 | $121,649\n"
    "Net income | 37,676 | 48,334\n"
    "Provision for credit losses | 6,389 | (9,256)\n"
    "CET1 capital ratio | 13.2 % | 12.0 %\n"
    "ROTCE | 18 | 23")


def test_only_real_figures_are_checked():
    text = "CET1 in the 2022 10-K was 13.2% on December 31, 2022 [a.pdf, 93], or $1.5 billion."
    assert [f.text for f in find_figures(text)] == ["13.2%", "$1.5 billion"]


def test_list_markers_and_percent_formulas_are_not_figures():
    text = "1. Headcount\n2) Inflation of 5%\n(41,636 / 76,140) * 100 = 54.7%"
    assert [f.text for f in find_figures(text)] == ["5%", "41,636", "76,140", "54.7%"]


@pytest.mark.parametrize("text", [
    "Revenue was $128,695 million.",
    "Revenue was $128.7 billion.",  # rounded, other unit
    "The provision was a benefit of $9,256 million.",  # shown as (9,256)
    "ROTCE was 18%.",  # table omits the percent sign
])
def test_figures_in_the_sources_are_found(text):
    result = verify_numbers(text, TABLE)
    assert result["verified"] and len(result["found"]) == 1


@pytest.mark.parametrize("text", [
    "Net income fell $10,658 million, or 22%, from $48,334 million to $37,676 million.",
    "The ratio rose 1.2 percentage points, from 12.0% to 13.2%.",
    "The swing was $15,645 million, from a $9,256 million benefit to a $6,389 million expense.",
])
def test_calculations_shown_with_their_inputs_are_derived(text):
    result = verify_numbers(text, TABLE)
    assert result["verified"] and result["derived"]


@pytest.mark.parametrize("text, bad", [
    ("Revenue was $128,965 million.", "$128,965 million"),
    ("Revenue was $128.7 million.", "$128.7 million"),  # wrong unit
    ("CET1 was 13.4%.", "13.4%"),
    ("Net income fell 25%, from $48,334 million to $37,676 million.", "25%"),
    ("Net income fell 22%.", "22%"),  # inputs not shown, so it cannot be checked
])
def test_wrong_or_uncheckable_figures_are_unsupported(text, bad):
    assert verify_numbers(text, TABLE)["unsupported"] == [bad]


def test_table_unit_is_respected():
    source = chunks("(in billions) | 2022\nLoans | 135.7")
    assert verify_numbers("Loans were $135.7 billion.", source)["verified"]
    assert not verify_numbers("Loans were $135.7 million.", source)["verified"]


def test_answer_reports_unsupported_figures(monkeypatch):
    reply = {"message": {"content": "Revenue was $999 million [a.pdf, 1]."}}
    monkeypatch.setitem(sys.modules, "ollama", SimpleNamespace(chat=lambda **kwargs: reply))
    assert answer("Revenue?", TABLE)["numbers"]["unsupported"] == ["$999 million"]


def test_answer_length_is_capped(monkeypatch):
    """Without a cap, a model that repeats itself can keep a request busy for hours."""
    calls = []

    def chat(**kwargs):
        calls.append(kwargs)
        return {"message": {"content": "x"}}

    monkeypatch.setitem(sys.modules, "ollama", SimpleNamespace(chat=chat))
    answer("Revenue?", TABLE)
    assert calls[0]["options"]["num_predict"] == MAX_ANSWER_TOKENS
