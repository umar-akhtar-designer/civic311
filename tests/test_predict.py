"""Fast regression tests for the triage engine. Run: pytest -q"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from predict import ABSTAIN_THRESHOLD, triage  # noqa: E402
from schema import CATEGORIES, DEPARTMENTS, SLA_DAYS  # noqa: E402


def test_schema_is_complete():
    assert set(CATEGORIES) == set(DEPARTMENTS) == set(SLA_DAYS)
    assert len(CATEGORIES) == 10


@pytest.mark.parametrize("text,expected", [
    ("There is a huge pothole on De Anza Blvd near the library", "pothole_street"),
    ("The streetlight at Bollinger and Miller has been out for weeks", "streetlight"),
    ("A tree branch fell across the road and is blocking a lane", "tree_vegetation"),
    ("Someone spray painted graffiti on the wall at Memorial Park", "graffiti"),
    ("A mattress and old tires were dumped in the alley", "illegal_dumping"),
    ("Water is gushing from a broken pipe on Stevens Creek", "water_drain"),
    ("The stop sign at the crosswalk is missing", "traffic_sign"),
    ("The swing at the playground is broken", "park_facility"),
    ("A van with flat tires has been parked here for a month", "abandoned_vehicle"),
])
def test_routing(text, expected):
    assert triage(text)["category"] == expected


def test_result_shape_and_ranges():
    r = triage("huge pothole on De Anza Blvd")
    assert 0.0 <= r["confidence"] <= 1.0
    assert 0.0 <= r["urgency_probability"] <= 1.0
    assert r["urgency"] in {"urgent", "routine"}
    assert len(r["top3"]) == 3
    assert abs(sum(t["probability"] for t in r["top3"]) - 1.0) < 0.5
    assert r["department"] in DEPARTMENTS.values()
    assert r["needs_human_review"] == (r["confidence"] < ABSTAIN_THRESHOLD)


def test_explanation_is_present():
    r = triage("pothole on De Anza Blvd")
    assert r["explanation"], "linear model should expose driving terms"
    assert all(e["weight"] > 0 for e in r["explanation"])


def test_empty_text_rejected():
    with pytest.raises(ValueError):
        triage("   ")
