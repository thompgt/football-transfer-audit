"""Which country a transfer's league is in, and a league key safe to aggregate on.

Transfermarkt's league labels are not unique. In this dataset:

* ``Super League`` covers the Chinese Super League (GZ Evergrande, SIPG,
  JS Suning...), the Swiss Super League (Basel, Young Boys, Sion) and the
  Greek Super League (Olympiacos, PAOK, Panathinaikos);
* ``Premier Liga`` covers Russia (Zenit, CSKA) and Ukraine (Shakhtar, Dynamo
  Kyiv);
* ``Premier League`` includes Egyptian clubs (Al Ahly, Pyramids FC);
* ``Primera División`` is Argentina, Uruguay and Chile here, not Spain;
* ``Bundesliga`` (without "1.") is Austria (Salzburg, Rapid), not Germany.

The original ``LEAGUE_TO_COUNTRY`` dictionary keyed on the bare label, so it
assigned every ``Primera División`` club to Spain and every ``Super League``
club to China, spelt "China" while FIFA spells the nationality "China PR".
Both feed the model: ``Home_Nation_Transfer`` compares the league's country to
the player's nationality, and buying-league strength aggregates fees by league
label, which pooled the 2016-17 Chinese spending boom with Swiss transfers.

Country names follow FIFA's nationality spelling so the two compare directly.
"""

from __future__ import annotations

# Unambiguous labels. Labels that are a bare country name (Transfermarkt uses
# them when it has no league for a club, e.g. " Russia") resolve to that country.
LEAGUE_COUNTRY = {
    "Premier League": "England", "Championship": "England", "League One": "England",
    "U18 Premier League": "England",
    "LaLiga": "Spain", "LaLiga2": "Spain", "2ª B - Grupo I": "Spain", "2ª B - Grupo III": "Spain",
    "Serie A": "Italy", "Serie B": "Italy", "Serie C - A": "Italy", "Serie C - B": "Italy",
    "Primavera B": "Italy",
    "1.Bundesliga": "Germany", "2.Bundesliga": "Germany", "3.Liga": "Germany",
    "Bundesliga": "Austria",
    "Ligue 1": "France", "Ligue 2": "France", "Championnat National": "France", "Rel. Ligue 1": "France",
    "Liga NOS": "Portugal", "Ledman Liga Pro": "Portugal",
    "Eredivisie": "Netherlands",
    "Jupiler Pro League": "Belgium", "Proximus League": "Belgium",
    "Série A": "Brazil", "Série B": "Brazil", "Serie A Segunda Etapa": "Brazil",
    "Süper Lig": "Turkey",
    "Premiership": "Scotland",
    "MLS": "United States",
    "Liga MX Apertura": "Mexico", "Liga MX Clausura": "Mexico",
    "Torneo Final": "Argentina", "Torneo Inicial": "Argentina", "Primera B Nacional": "Argentina",
    "Professional League": "Saudi Arabia",
    "UAE Gulf League": "United Arab Emirates",
    "Stars League": "Qatar",
    "J1 League": "Japan",
    "Korean FA Cup": "Korea Republic",
    "SuperLiga": "Serbia",
    "Superligaen": "Denmark", "Superligaen Championship round": "Denmark",
    "Liga 1": "Romania", "Liga 1 - Championship group": "Romania",
    "1.HNL": "Croatia",
    "HET Liga": "Czech Republic",
    "Ekstraklasa": "Poland",
    "NB I.": "Hungary",
    "Ligat ha'Al": "Israel",
    "Allsvenskan": "Sweden",
    "Eliteserien": "Norway",
    "Botola Pro": "Morocco",
    "Ligue I Pro": "Tunisia",
    "A Grupa - Championship gr.": "Bulgaria",
    "Liga Águila II": "Colombia",
    "1.Division": "Russia",
    "Segunda División": "Uruguay",
}

# Labels shared by more than one country: resolved by the club.
AMBIGUOUS = {"Super League", "Premier Liga", "Primera División", "Premier League"}

CLUB_COUNTRY = {
    # Super League
    "BJ Renhe": "China PR", "BJ Sinobo Guoan": "China PR", "CC Yatai": "China PR",
    "CQ Dangdai Lif.": "China PR", "DL Yifang": "China PR", "GZ Evergrande": "China PR",
    "GZ R&F": "China PR", "HB CFFC": "China PR", "HN Jianye": "China PR", "JS Suning": "China PR",
    "Liaoning FC": "China PR", "QD Jonoon": "China PR", "SD Luneng": "China PR",
    "SH Shenhua": "China PR", "SIPG": "China PR", "TJ Quanjian": "China PR", "TJ Teda": "China PR",
    "YB Funde": "China PR", "ZJ Greentown": "China PR",
    "BSC Young Boys": "Switzerland", "FC Basel": "Switzerland", "FC Sion": "Switzerland",
    "FC Zürich": "Switzerland",
    "Olympiacos": "Greece", "PAOK Saloniki": "Greece", "Panathinaikos": "Greece",
    # Premier Liga
    "Dnipro": "Ukraine", "Dynamo Kyiv": "Ukraine", "Metalist": "Ukraine", "Metalurh D.": "Ukraine",
    "Metalurh Z.": "Ukraine", "Shakhtar D.": "Ukraine", "Zorya Lugansk": "Ukraine",
    # Premier League (non-English)
    "Ahly": "Egypt", "Pyramids FC": "Egypt",
    # Primera División
    "Nacional": "Uruguay", "Peñarol": "Uruguay", "Rentistas": "Uruguay",
    "U. de Chile": "Chile",
}

# Default country for an ambiguous label when the club is not listed above.
AMBIGUOUS_DEFAULT = {"Super League": "China PR", "Premier Liga": "Russia",
                     "Primera División": "Argentina", "Premier League": "England"}

# Split-season labels that are one competition.
_ALIASES = {"Torneo Final": "Primera División", "Torneo Inicial": "Primera División",
            "Liga MX Apertura": "Liga MX", "Liga MX Clausura": "Liga MX",
            "Superligaen Championship round": "Superligaen", "Liga 1 - Championship group": "Liga 1",
            "Serie A Segunda Etapa": "Série A"}


def league_country(league, club=None):
    """Country of ``league`` (FIFA nationality spelling), using ``club`` if the label is shared."""
    if not isinstance(league, str):
        return None
    name = league.strip()
    if league in AMBIGUOUS or name in AMBIGUOUS:
        return CLUB_COUNTRY.get(club, AMBIGUOUS_DEFAULT[name])
    if name in LEAGUE_COUNTRY:
        return LEAGUE_COUNTRY[name]
    if league != name:  # " Russia", " England": Transfermarkt's country-only label
        return {"China": "China PR"}.get(name, name)
    return None


def league_key(league, club=None) -> str | None:
    """A league identifier that is unique across countries, for aggregating fees."""
    country = league_country(league, club)
    if country is None:
        return None
    name = league.strip()
    return f"{country} · {_ALIASES.get(name, name)}"
