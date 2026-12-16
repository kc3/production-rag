"""Tests for rag_app.generation.excerpts. The passages are real filing text. Offline."""

from rag_app.generation.excerpts import (
    add_excerpts,
    claims_by_passage,
    find_excerpts,
)

META = """META · FY2025 · Item 7 MD&A · Consolidated and Segment Results

• Long-term debt was $58.74 billion as of December 31, 2025.

• Effective tax rate was 30% for the year ended December 31, 2025. This includes the effects of the implementation of the One Big Beautiful Bill Act during the third quarter of 2025. Absent the valuation allowance charge as of the enactment date, our 2025 effective tax rate would have decreased by 17 percentage points to 13%.

• Headcount was 78,865 as of December 31, 2025, an increase of 6% year-over-year."""

GOOGL = """GOOGL · FY2024 · Item 7 MD&A · Sales and Marketing

Sales and marketing expenses decreased $109 million from 2023 to 2024, due to a combination of factors.

The following table presents general and administrative expenses (in millions, except percentages):

| Year Ended December 31, |  |  |
| --- | --- | --- |
| 2023 | 2024 |  |
| General and administrative expenses | $16,425 | $14,188 |
| General and administrative expenses as a percentage of revenues | 5% | 4% |"""


def test_each_marker_gets_the_words_in_front_of_it():
    claims = claims_by_passage(
        "In 2024, headcount grew 10% [1], while in 2025 it grew 6% [2][4]. It slowed [1, 2]."
    )
    assert claims[1] == ["In 2024, headcount grew 10%", "It slowed"]
    assert claims[2] == ["while in 2025 it grew 6%", "It slowed"]
    assert claims[4] == ["while in 2025 it grew 6%"]


def test_picks_the_sentence_and_copies_it_exactly():
    [e] = find_excerpts(META, ["In 2025, headcount increased by 6%"])
    assert e["quote"] == (
        "Headcount was 78,865 as of December 31, 2025, an increase of 6% year-over-year."
    )
    assert e["quote"] in META and e["before"] == e["after"] == ""


def test_neighbouring_sentences_give_context():
    [e] = find_excerpts(META, ["The One Big Beautiful Bill Act affected the rate"])
    assert e["quote"].startswith("This includes the effects")
    assert "Effective tax rate was 30%" in e["before"]
    assert e["after"].startswith("Absent the valuation allowance")


def test_table_row_with_its_years_over_the_right_columns():
    [e] = find_excerpts(GOOGL, ["General and administrative expenses were $14,188"])
    assert e["row"] == ["General and administrative expenses", "$16,425", "$14,188"]
    assert e["heading"][-1] == ["", "2023", "2024"]


def test_two_claims_give_two_excerpts_without_repeats():
    claims = ["Debt was $58.74 billion", "Headcount rose 6%", "Headcount was 78,865"]
    quotes = [e["quote"] for e in find_excerpts(META, claims)]
    assert [q.split()[0] for q in quotes] == ["Long-term", "Headcount"]
    assert len(find_excerpts(META, ["Headcount was 78,865", "Headcount rose 6%"])) == 1


def test_neighbouring_picks_become_one_excerpt():
    claims = [
        "The rate would have decreased to 13%",
        "It includes the One Big Beautiful Bill Act",
    ]
    [e] = find_excerpts(META, claims)
    assert e["quote"].startswith("This includes the effects")
    assert e["quote"].endswith("to 13%.") and e["quote"] in META
    assert "Effective tax rate was 30%" in e["before"] and e["after"] == ""


def test_only_cited_passages_get_excerpts_and_bad_input_is_harmless():
    passages = [{"n": 1}, {"n": 2}, {"n": 3}]
    out = add_excerpts(passages, [META, GOOGL], "Headcount was 78,865 [1]. See [3].")
    assert out[0]["excerpts"] and out[1] == {"n": 2} and out[2] == {"n": 3}
    assert passages[0] == {"n": 1}  # the cached answer is not changed
    assert find_excerpts("", ["anything"]) == []
