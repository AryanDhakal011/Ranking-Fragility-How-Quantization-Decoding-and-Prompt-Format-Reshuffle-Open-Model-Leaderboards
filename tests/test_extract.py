from decimal import Decimal

import pytest

from rankfrag.extract import gsm_gold, gsm_lenient, gsm_strict, mc_lenient, mc_strict

OPTIONS = ("mars", "moon", "earth", "venus")


@pytest.mark.parametrize(
    ("text", "template", "strict", "lenient"),
    [
        ("A", "T0", "A", "A"),
        (" B", "T1", "B", "B"),
        ("[C]", "T2", "C", "C"),
        ("(D).", "T3", "D", "D"),
        ("\n B. Because", "T4", "B", "B"),
        ("The answer is (B)", "T0", None, "B"),
        ("answer: c", "T5", None, "C"),
        ("Answer: (D)", "T5", "D", "D"),
        ("Answer:A.", "T5", "A", "A"),
        ("Answer: B extra", "T5", "B", "B"),
        ("Answer: C:", "T5", None, "C"),
        ("", "T0", None, None),
        ("b", "T0", None, None),
        ("A planet is mentioned", "T5", None, None),
        ("A planet", "T0", "A", "A"),
        ("Definitely A. Next", "T0", None, "A"),
        ("Definitely (A)", "T1", None, "A"),
        ("It is D", "T4", None, "D"),
        ("I choose option d", "T5", None, "D"),
        ("option beta", "T5", None, None),
        ("choice D and option C", "T4", None, "D"),
        ("B/C", "T0", None, "B"),
        ("AB", "T0", None, None),
        ("B C", "T3", "B", "B"),
        (" Earth! ", "T0", None, "C"),
        ("VENUS", "T0", None, "D"),
        ("The moon", "T5", None, None),
        ("A is a letter", "T5", None, None),
        ("x" * 81 + " C", "T0", None, None),
        ("x" * 81 + " option c", "T0", None, "C"),
    ],
)
def test_mc(text, template, strict, lenient):
    assert mc_strict(text, template) == strict
    assert mc_lenient(text, template, OPTIONS) == lenient


@pytest.mark.parametrize(
    ("text", "template", "strict", "lenient"),
    [
        ("Final answer: 1", "G0", "1", "1"),
        ("Final answer: 0", "G0", "0", "0"),
        ("Final answer: -2", "G2", "-2", "-2"),
        ("#### 3", "G1", "3", "3"),
        ("#### -4.5", "G1", "-4.5", "-4.5"),
        ("#### 5,000.", "G1", "5000", "5000"),
        ("Final answer: 6.5.", "G2", "6.5", "6.5"),
        ("  Final answer:\t7 ", "G0", "7", "7"),
        ("8\nFinal answer: 9\n", "G0", "9", "9"),
        ("#### 10\n11", "G1", "10", "10"),
        ("Final answer: 12 units", "G0", None, "12"),
        ("Final answer: 13", "G1", None, "13"),
        ("#### 14", "G2", None, "14"),
        ("The result is -15.", "G0", None, "-15"),
        ("16 + 17 = 33", "G1", None, "33"),
        ("none", "G1", None, None),
        ("", "G2", None, None),
        ("final answer: 18", "G0", None, "18"),
        ("####", "G1", None, None),
        ("Final answer: $19", "G2", None, "19"),
        ("Final answer:\n20", "G0", None, "20"),
        ("x #### 21", "G1", None, "21"),
        ("Final answer: 22.00", "G2", "22", "22"),
        ("#### 23,000.01", "G1", "23000.01", "23000.01"),
        ("1 2 24.5", "G2", None, "24.5"),
        ("#### -0", "G1", "0", "0"),
    ],
)
def test_gsm(text, template, strict, lenient):
    assert gsm_strict(text, template) == (Decimal(strict) if strict is not None else None)
    assert gsm_lenient(text, template) == (Decimal(lenient) if lenient is not None else None)


def test_gold():
    assert gsm_gold("Reasoning #### $1,230.50") == Decimal("1230.50")


def test_option_equality_requires_unique_match():
    assert mc_lenient("moon", "T0", ("Moon", "moon", "earth", "venus")) is None
