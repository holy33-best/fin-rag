import json
import sys
from types import SimpleNamespace

import pytest

from ingest.chunker import Chunk
from llm.answer import answer
from llm.calculate import NOT_FOUND, calculate, needs_calculation
from llm.verify import verify_numbers

CHUNKS = [
    Chunk("c1", "a.pdf", 46, "Year ended December 31, (in millions, except per share data) | 2022 | 2021\n"
          "Net income | $37,676 | $48,334\n"
          "Provision for credit losses | 6,389 | (9,256)\n"
          "Compensation expense | 41,636 | 38,567\n"
          "Total noninterest expense | 76,140 | 71,343\n"
          "Dividends per share | 4.00 | 3.80\n"
          "Client advisors | 5,029 | 4,725\n"
          "Active customers (in thousands) | 49,710 | 45,452"),
    Chunk("c2", "a.pdf", 93, "(in millions, except ratios) | December 31, 2022 | Capital ratio requirements\n"
          "CET1 capital ratio | 13.2 % | 12.0 %"),
]


def run(operation, first, second, chunks=CHUNKS):
    def pick(item):
        return dict(zip(("label", "value", "kind"), item))
    reply = json.dumps({"operation": operation, "first": pick(first), "second": pick(second)})
    return calculate("prompt", chunks, lambda prompt, schema: reply)


def test_change_reports_amount_percent_and_pages():
    text = run("change", ("Net income 2022", "$37,676", "dollars"), ("Net income 2021", "$48,334", "dollars"))
    assert text == (
        "Decrease of $10,658 million (22.1%). Based on Net income 2022: $37,676 million [a.pdf, 46]; "
        "Net income 2021: $48,334 million [a.pdf, 46].")
    assert verify_numbers(text, CHUNKS)["verified"]


def test_years_come_from_the_columns_not_the_model():
    text = run("change", ("Net income 2021", "37,676", "dollars"), ("Net income 2022", "48,334", "dollars"))
    assert text.startswith("Decrease of $10,658 million")
    assert "Net income 2022: $37,676 million" in text and "Net income 2021: $48,334 million" in text


@pytest.mark.parametrize("operation, first, second, expected", [
    ("change", ("Provision 2022", "6,389", "dollars"), ("Provision 2021", "(9,256)", "dollars"),
     "Increase of $15,645 million."),  # no percentage, as the base is negative
    ("share", ("Compensation expense 2022", "41,636", "dollars"),
     ("Total noninterest expense 2022", "76,140", "dollars"), "Share: 54.7%."),
    ("difference", ("CET1 ratio", "13.2%", "percent"), ("Requirement", "12.0%", "percent"),
     "Difference: 1.2 percentage points above."),
    ("change", ("Client advisors 2022", "5,029", "count"), ("Client advisors 2021", "4,725", "count"),
     "Increase of 304 (6.4%)."),
    ("change", ("Active customers 2022", "49,710", "count"), ("Active customers 2021", "45,452", "count"),
     "Increase of 4,258 thousand (9.4%)."),
    ("change", ("Dividends per share 2022", "$4.00", "dollars"), ("Dividends per share 2021", "$3.80", "dollars"),
     "Increase of $0.20 (5.3%)."),
    ("difference", ("Net income 2022", "$37,676", "dollars"), ("Net income 2021", "$48,334", "dollars"),
     "Decrease of $10,658 million (22.1%)."),  # a gap between two years is a change
    ("sum", ("Compensation expense 2022", "41,636", "dollars"), ("Compensation expense 2021", "38,567", "dollars"),
     "Total: $80,203 million."),
])
def test_operations_and_units(operation, first, second, expected):
    assert run(operation, first, second).startswith(expected)


@pytest.mark.parametrize("operation, first, second", [
    ("change", ("Net income 2022", "$37,676", "dollars"), ("Net income 2021", "$43,700", "dollars")),  # invented
    ("change", ("Net income 2022", "$37,676", "dollars"), ("Net income 2021", "$37,676", "dollars")),  # same year
    ("not_found", ("x", "$37,676", "dollars"), ("y", "$48,334", "dollars")),
    ("difference", ("CET1 ratio", "13.2%", "percent"), ("Net income", "$37,676", "dollars")),
    ("share", ("Total noninterest expense 2021", "71,343", "dollars"),
     ("Total noninterest expense 2022", "76,140", "dollars")),  # different years
    ("share", ("Total noninterest expense 2022", "76,140", "dollars"),
     ("Compensation expense 2022", "41,636", "dollars")),  # over 100%
])
def test_declines_when_the_figures_do_not_support_it(operation, first, second):
    assert run(operation, first, second) == NOT_FOUND


@pytest.mark.parametrize("reply", ["", "{\"operation\": \"change\"", "[]", "{\"operation\": \"sum\"}"])
def test_malformed_replies_are_declined(reply):
    assert calculate("prompt", CHUNKS, lambda prompt, schema: reply) == NOT_FOUND


@pytest.mark.parametrize("question, expected", [
    ("By how much did revenue change from 2021 to 2022?", True),
    ("What share of revenue came from fees?", True),
    ("How many more employees were there in 2022?", True),
    ("How many employees did the bank have?", False),
    ("Why did expenses increase in 2022?", False),
    ("What was the CET1 ratio?", False),
])
def test_routing(question, expected):
    assert needs_calculation(question) == expected


def test_answer_uses_the_schema_only_for_calculations(monkeypatch):
    schemas = []

    def chat(model, format, options, messages):
        schemas.append(format)
        return {"message": {"content": "not json"}}

    monkeypatch.setitem(sys.modules, "ollama", SimpleNamespace(chat=chat))
    assert answer("What was the CET1 ratio?", CHUNKS)["answer"] == "not json"
    assert answer("By how much did net income change?", CHUNKS)["answer"] == NOT_FOUND
    assert schemas[0] is None and schemas[1]["type"] == "object"
