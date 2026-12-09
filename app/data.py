"""Read-only access to the audit outputs and the fitted explorer model."""

from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd

from app import REPO_ROOT

RESULTS = REPO_ROOT / "results"


class ResultsMissing(FileNotFoundError):
    """The audit has not been run, so there is nothing truthful to show."""


def _read_json(name: str) -> dict:
    path = RESULTS / name
    if not path.exists():
        raise ResultsMissing(f"{path} is missing. Run `python scripts/run_audit.py` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(name: str) -> pd.DataFrame:
    path = RESULTS / name
    if not path.exists():
        raise ResultsMissing(f"{path} is missing. Run `python scripts/run_audit.py` first.")
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def scorecard() -> dict:
    return _read_json("scorecard.json")


@lru_cache(maxsize=1)
def region_stats() -> dict:
    return _read_json("region_stats.json")


@lru_cache(maxsize=1)
def run_metadata() -> dict:
    return _read_json("run_metadata.json")


@lru_cache(maxsize=1)
def techniques() -> dict:
    """The notebook's fairness techniques rebuilt on the audit pipeline (``fta.techniques``)."""
    return _read_json("techniques.json")


@lru_cache(maxsize=1)
def ambiguity() -> pd.DataFrame:
    return _read_csv("ambiguity.csv")


@lru_cache(maxsize=1)
def attrition() -> pd.DataFrame:
    return _read_csv("attrition.csv")


@lru_cache(maxsize=1)
def model_selection() -> pd.DataFrame:
    """Rolling-origin CV inside the training seasons (``scripts/select_model.py``)."""
    return _read_csv("model_selection.csv")


@lru_cache(maxsize=1)
def proxy_leakage() -> pd.DataFrame:
    return _read_csv("proxy_leakage.csv")


def primary_model_card() -> dict:
    card = scorecard()
    return next(m for m in card["models"] if m["model"] == card["primary_model"])


@lru_cache(maxsize=1)
def explorer():
    """The fitted explorer (disk-cached; ~5 s on first build)."""
    from fta.explorer import load_or_build

    return load_or_build()


@lru_cache(maxsize=1)
def player_options() -> list[dict]:
    """Select options grouped by split, holdout first, most expensive first."""
    players = explorer().players()
    groups = []
    for split, label in (("holdout", "2018 holdout (out of sample)"), ("train", "Training seasons (in sample)")):
        sub = players[players["split"] == split].sort_values("Transfer_fee_in_mln", ascending=False)
        groups.append({
            "group": label,
            "items": [
                {"value": str(idx),
                 "label": f"{r.Name} · {r.Season_transferred} · {r.Team_from} → {r.Team_to}"}
                for idx, r in sub.iterrows()
            ],
        })
    return groups


def default_player() -> str:
    return player_options()[0]["items"][0]["value"]
