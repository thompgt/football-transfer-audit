"""Model card: intended use, limits, data terms and provenance."""

from __future__ import annotations

from datetime import datetime

import dash
import dash_mantine_components as dmc

from app import data
from app.components import callout, data_table, fmt_meur, fmt_pct, icon, page_header, section

dash.register_page(__name__, path="/model-card", name="Model card", order=7, section="About",
                   icon="tabler:id-badge-2", nav_hint="Use, limits and data terms")


def _bullets(items, icon_name, color):
    return dmc.List(
        [dmc.ListItem(dmc.Text(i, size="sm")) for i in items],
        spacing="xs",
        icon=dmc.ThemeIcon(icon(icon_name, 14), size=22, radius="xl", color=color, variant="light"),
    )


def layout(**_):
    try:
        card = data.scorecard()
        meta = data.run_metadata()
    except data.ResultsMissing as exc:
        return callout("Audit results not found", str(exc), "warn")

    primary = data.primary_model_card()
    cfg = card["audit_config"]
    ex = data.explorer()
    generated = datetime.fromisoformat(meta["generated_utc"]).strftime("%d %b %Y, %H:%M UTC")

    overview = section(
        "Model",
        None,
        data_table(
            ["Property", "Value"],
            [
                ["Type", "Random Forest regressor, 300 trees (scikit-learn)"],
                ["Target", "Transfer fee in M€, divided by that season's median fee in training; "
                           "converted back for display"],
                ["Inputs", f"{len(ex.features)} features, chosen by cross-validation inside the training "
                           f"seasons: {', '.join(ex.features)}. FIFA data from the edition released before "
                           "the window; league and club strength from strictly earlier seasons"],
                ["Training data", f"{meta['n_train']} matched transfers, seasons "
                                  f"{', '.join(map(str, cfg['train_seasons']))}"],
                ["Evaluation", f"{meta['n_test']} matched transfers from the {cfg['holdout_season']} season, "
                               "never seen in training"],
                ["Holdout accuracy", f"MAE {fmt_meur(primary['mae'])} · RMSE {fmt_meur(primary['rmse'])} · "
                                     f"R² {primary['r2']:.2f}"],
                ["Prediction interval", f"{int(ex.interval_level * 100)}% split-conformal on relative "
                                        "out-of-bag errors (width scales with the fee). Holdout coverage {fmt_pct(ex.holdout_coverage)}"],
                ["Fairness verdict", f"{card['verdict']}: {primary['basis']}"],
            ],
        ),
    )

    use = dmc.SimpleGrid(
        [
            section("Intended use", None, _bullets([
                "Teaching and research on how to audit a regression model for group disparities.",
                "Exploring how data joins, sample size and uncertainty shape a fairness conclusion.",
                "A worked example of reporting a fairness verdict honestly: what was tested and what could not be.",
            ], "tabler:check", "teal")),
            section("Not for", None, _bullets([
                "Valuing real players, negotiating fees, or any scouting or recruitment decision.",
                "Claims that the transfer market is or is not biased: the model sees only the most "
                "expensive 250 transfers per season.",
                "Commercial use of any kind. The underlying data is scraped and licensed for research only.",
            ], "tabler:x", "red")),
        ],
        cols={"base": 1, "md": 2},
        spacing="lg",
    )

    limits = section(
        "Limitations",
        "These cap how strong any conclusion from this model can be.",
        _bullets([
            "The data is the top 250 fees per season, not all transfers. Every result describes the expensive "
            "end of the market.",
            f"Join attrition is not random. {fmt_pct(1 - meta['match_rate'])} of in-scope transfers did not "
            "match a FIFA record, and match rates vary widely by league (see Join bias).",
            f"Samples are small. Only {primary['n_conclusive_groups']} regions reach n ≥ {cfg['min_support']} on "
            "the holdout. Everything else is inconclusive by declaration.",
            "FIFA ratings are opinions, not measurements, and are known to lag for players outside the major "
            "European leagues. That is a plausible source of disparity this data cannot separate from model bias.",
            "One holdout season. Results may not hold in other seasons or markets.",
            "Nationality can reach the model through correlated inputs. The counterfactual page only changes "
            "the explicit nationality inputs.",
        ], "tabler:alert-triangle", "yellow"),
    )

    data_terms = section(
        "Data and terms",
        None,
        dmc.Stack(
            [
                dmc.Text("Transfers: Kaggle “Football transfers 2000-2019”, scraped from Transfermarkt. "
                         "Ratings: Kaggle “FIFA 20 complete player dataset”, scraped from sofifa.com.",
                         size="sm"),
                dmc.Text("Neither dataset is first-party. Treat both as research and teaching use only. FIFA, "
                         "club names and Transfermarkt are trademarks of their owners; no affiliation is "
                         "implied. The repository licence covers the code and analysis only. Full provenance "
                         "and checksums: data/SOURCES.md and scripts/fetch_data.py.", size="sm", c="dimmed"),
            ],
            gap="xs",
        ),
    )

    provenance = section(
        "Reproducibility",
        None,
        data_table(
            ["Item", "Value"],
            [
                ["Results generated", generated],
                ["Python", meta["python"]],
                *[[pkg, ver] for pkg, ver in meta["packages"].items()],
                ["Random seed", str(cfg["random_seed"])],
                ["Rebuild the numbers", "python scripts/run_audit.py"],
            ],
        ),
    )

    return dmc.Stack(
        [
            page_header("Model card", "What this model is for, what it is not for, and what it rests on.",
                        "tabler:id-badge-2"),
            callout("This is an audit explorer, not a valuation tool",
                    "Every fee on this site is shown to examine the model's behaviour. None of them is an "
                    "estimate of what any player is worth.", "warn"),
            overview,
            use,
            limits,
            dmc.SimpleGrid([data_terms, provenance], cols={"base": 1, "lg": 2}, spacing="lg"),
        ],
        gap="lg",
    )
