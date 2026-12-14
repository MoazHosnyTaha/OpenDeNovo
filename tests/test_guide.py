"""The guide is generated from the same catalogue as the Workflow page."""

from __future__ import annotations

from opendenovo.service.guide import best_settings_html, search, sections
from opendenovo.service.recommendations import recommended_paths


def test_every_catalogued_setting_appears_in_the_best_settings_table() -> None:
    page = best_settings_html()
    assert page.count("<tr>") == len(recommended_paths()) + 1  # Plus the header row.
    assert "Generation steps" in page and "GPU workstation" in page


def test_sections_are_unique_and_have_content() -> None:
    found = sections()
    assert len({s.id for s in found}) == len(found)
    assert {
        "overview",
        "why",
        "start",
        "settings",
        "runs",
        "results",
        "limits",
        "glossary",
    } <= {s.id for s in found}
    assert all(s.title and s.blurb and len(s.text()) > 80 for s in found)


def test_search_ranks_titles_first_and_needs_every_word() -> None:
    assert [s.id for s in search("")] == [s.id for s in sections()]
    assert search("checkpoint")[0].id == "runs"
    assert {s.id for s in search("pareto front")} >= {"glossary"}
    assert search("zzzzqqq") == []
    both = search("docking exhaustiveness")
    assert both and all("docking" in s.text().lower() for s in both)
