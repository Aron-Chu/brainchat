"""The hand-written emote glossary: the shipped file parses, lookup folds case, bad edits fail loudly."""

import json

import pytest

from chatbrain import fake, glossary


def _doc(**emotes) -> bytes:
    return json.dumps({"format": glossary.GLOSSARY_FORMAT, "note": "made-up", "emotes": emotes}).encode()


GOOD = {"means": "laughing hard", "vibe": "laughing", "ironic": False}


def test_shipped_glossary_parses_and_covers_the_made_up_chat():
    g = glossary.load()
    assert len(g) >= 100
    assert all(m.vibe in glossary.VIBES for m in g.exact.values())
    # Every emote the made-up chat uses has a meaning, so Ask tests see glossary hints.
    missing = [name for name in fake.EMOTE_NAMES if g.lookup(name) is None]
    assert missing == []


def test_lookup_is_exact_first_then_case_insensitive():
    g = glossary.parse(_doc(KEKW=GOOD, Kappa={"means": "sarcasm", "vibe": "sarcasm", "ironic": True}))
    assert g.lookup("KEKW") == glossary.Meaning("laughing hard", "laughing", False)
    assert g.lookup("kekw") == g.lookup(" KEKW ") == g.lookup("KEKW")
    assert g.lookup("KAPPA").as_dict() == {"means": "sarcasm", "vibe": "sarcasm", "often_ironic": True}
    assert g.lookup("notAnEmote") is None
    assert g.lookup(None) is None  # type: ignore[arg-type]
    assert glossary.lookup("KEKW") is not None  # the shipped file


@pytest.mark.parametrize(
    "raw",
    [
        _doc(KEKW={**GOOD, "vibe": "furious"}),
        _doc(KEKW=GOOD, kekw=GOOD),
        _doc(KEKW={**GOOD, "source": "7tv"}),
        _doc(KEKW={"means": "x", "vibe": "laughing"}),
        _doc(KEKW={**GOOD, "ironic": "no"}),
        _doc(KEKW={**GOOD, "means": " "}),
        _doc(KEKW={**GOOD, "means": "x" * 101}),
        _doc(**{" KEKW": GOOD}),
        _doc(**{"x" * 41: GOOD}),
        _doc(),
        json.dumps({"format": "chatbrain-emote-glossary/2", "note": "", "emotes": {"KEKW": GOOD}}).encode(),
        json.dumps({"format": glossary.GLOSSARY_FORMAT, "emotes": {"KEKW": GOOD}}).encode(),
    ],
    ids=["bad_vibe", "case_collision", "extra_key", "missing_key", "ironic_not_bool", "blank_means",
         "long_means", "edge_space", "long_name", "empty", "wrong_format", "no_note"],
)  # fmt: skip
def test_parse_refuses_bad_edits(raw):
    with pytest.raises(ValueError, match="emote glossary"):
        glossary.parse(raw)


def test_missing_file_means_no_hints_but_a_broken_one_raises(tmp_path, monkeypatch):
    missing = tmp_path / "missing.json"
    broken = tmp_path / "broken.json"
    broken.write_bytes(_doc(KEKW={**GOOD, "vibe": "furious"}))
    monkeypatch.setattr(glossary, "load", lambda: glossary.parse(missing.read_bytes()))
    assert glossary.lookup("KEKW") is None
    monkeypatch.setattr(glossary, "load", lambda: glossary.parse(broken.read_bytes()))
    with pytest.raises(ValueError, match="vibe"):
        glossary.lookup("KEKW")
