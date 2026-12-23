"""Line list of October 2026: the added lines exist, and resonance doublets have the ratio of their gf values."""

from pathlib import Path

import pytest
from astropy.table import Table

CSV = Path(__file__).resolve().parents[1] / "dotfit" / "data" / "emission_lines" / "emission_lines.csv"


@pytest.fixture(scope="module")
def lines():
    table = Table.read(CSV, format="ascii.csv")
    return {row["key"]: row for row in table}


@pytest.mark.parametrize("key, wave", [("MgI-5169", 5168.8), ("[CIII]-1907", 1906.683), ("[NIV]-1483", 1483.3),
                                       ("[NiII]-7414", 7413.7), ("[OII]-7332", 7331.68), ("MgII-9221", 9220.78)])
def test_added_lines(lines, key, wave):
    assert float(lines[key]["wave_vac"]) == pytest.approx(wave, abs=0.3)


@pytest.mark.parametrize("weak", ["CIV-1551", "NV-1243", "MgII-2804", "CaII-3970"])
def test_resonance_doublets_are_two_to_one(lines, weak):
    """The weak member was 0.25 (g_upper f) until 2026-10-09; g_lower f gives 0.5."""
    assert float(lines[weak]["line_ratio"]) == pytest.approx(0.5, abs=0.03)
