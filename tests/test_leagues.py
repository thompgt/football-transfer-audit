"""League labels are not unique across countries; the key must say which country."""

from __future__ import annotations

from fta.leagues import league_country, league_key


def test_super_league_resolves_by_club():
    assert league_country("Super League", "FC Basel") == "Switzerland"
    assert league_country("Super League", "Olympiacos") == "Greece"
    assert league_country("Super League", "GZ Evergrande") == "China PR"


def test_primera_division_is_not_spain():
    assert league_country("Primera División", "River Plate") == "Argentina"
    assert league_country("LaLiga", "Real Madrid") == "Spain"


def test_bundesliga_without_prefix_is_austria():
    assert league_country("Bundesliga", "RB Salzburg") == "Austria"
    assert league_country("1.Bundesliga", "Bayern Munich") == "Germany"


def test_keys_separate_same_label_in_different_countries():
    assert league_key("Premier Liga", "Zenit S-Pb") != league_key("Premier Liga", "Shakhtar D.")
    assert league_key("Super League", "FC Basel") != league_key("Super League", "SIPG")
