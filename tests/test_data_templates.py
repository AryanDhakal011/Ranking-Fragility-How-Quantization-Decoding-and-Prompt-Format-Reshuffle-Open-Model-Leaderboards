import pytest

from rankfrag.data import Item, clean_hellaswag, ordered_items
from rankfrag.templates import GSM_TEMPLATES, MC_TEMPLATES, build_prompt


@pytest.mark.parametrize("template", MC_TEMPLATES)
def test_mc_content_and_no_gold(template):
    options = ("aardvark", "barberry", "capybara", "dogwood")
    item = Item("unit", "What is the exact answer?", "testing", options, "B")
    prompt = build_prompt(item, template)
    alternate = Item(item.item_id, item.question, item.subject, item.options, "D")
    assert build_prompt(alternate, template) == prompt
    assert all(prompt.content.count(field) == 1 for field in (item.question, *options))
    assert prompt.chat == (template in ("T4", "T5"))
    assert prompt.max_tokens == 32


@pytest.mark.parametrize("template", GSM_TEMPLATES)
def test_gsm_content_and_no_gold(template):
    item = Item("unit", "What is the exact answer?", "math", (), "101956")
    prompt = build_prompt(item, template)
    assert item.question in prompt.content
    assert item.gold not in prompt.content
    assert prompt.max_tokens == 400
    assert not prompt.letter_choices


def test_stratification_is_deterministic():
    items = [Item(str(i), "q", str(i % 3), (), "A") for i in range(17)]
    first = ordered_items(items, stratify=True)
    assert first == ordered_items(items, stratify=True)
    assert set(first) == set(items)
    assert len({i.subject for i in first[:3]}) == 3


def test_hellaswag_preprocessing():
    assert clean_hellaswag(" Intro [title] Start [unrelated] now") == "Intro. Start now"
