"""Validation sensitivity, ablations, and research evaluation tables."""

from __future__ import annotations

from datetime import datetime
from itertools import product

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from electricity_moe.backtesting.walk_forward import walk_forward
from electricity_moe.evaluation.expert_metrics import EXPERT_PREDICTIONS, metrics, oracle
from electricity_moe.evaluation.statistical_tests import (
    block_intervals,
    diebold_mariano,
    holm,
    paired_days,
)
from electricity_moe.features.expert_inputs import ISSUE
from electricity_moe.models.sample_weighting import EXPERT_NAMES
from electricity_moe.online.state import OnlineConfig

PRIMARY = (("B12", "B05"), ("B13", "B05"), ("B12", "B04"), ("B13", "B04"))


class ExperimentConfig(BaseModel, extra="forbid"):
    online: OnlineConfig = Field(default_factory=OnlineConfig)
    seed: int = 20261225
    hac_lag_days: int = Field(default=7, ge=0)
    block_days: tuple[int, ...] = (1, 3, 7)
    bootstrap_draws: int = Field(default=500, ge=10)
    relevance_threshold: float = Field(default=0.5, gt=0, le=1)
    minimum_validation_labels: int = Field(default=96, ge=2)
    sensitivity: bool = True


def _update(config: OnlineConfig, **changes) -> OnlineConfig:
    return OnlineConfig.model_validate({**config.model_dump(), **changes})


def sensitivity_specs(base: OnlineConfig) -> dict[str, OnlineConfig]:
    grids = {
        "window_hours": (1, 3, 6, 12, 24, 48, 168),
        "window_count": (24, 96),
        "ewma_alpha": (0.05, 0.3),
        "ewma_tau_hours": (3, 24),
        "learning_rate": (0.05, 0.4),
        "fundamental": (0.0, 0.5, 2.0),
        "performance": (0.5, 2.0),
        "prior_strength": (0, 64),
        "penalty": (0.0, 0.2),
        "hysteresis": (0.0, 0.2),
        "holding_minutes": (0, 60),
        "smoothing": (0.2, 1.0),
        "gate_temperature": (0.25, 1.0),
        "weight_temperature": (0.25, 1.0),
        "drift_threshold": (4, 16),
        "floor": (0, 0.08),
        "fixed_share": (0.0, 0.15),
        "prior": ("uniform", "best"),
        "daily_reset": (True,),
    }
    specs = {"default": base}
    for key, values in grids.items():
        for value in values:
            if getattr(base, key) == value:
                continue
            changes = {key: value}
            if key == "window_count":
                changes["window_hours"] = None
            if key in {"ewma_alpha", "ewma_tau_hours"}:
                changes["loss"] = "ewma"
            if key in {"learning_rate", "fixed_share"}:
                changes["soft_method"] = "hedge"
            if key == "drift_threshold":
                changes["drift_response"] = True
            specs[f"{key}={value}"] = _update(base, **changes)
    return specs


def ablation_specs(base: OnlineConfig) -> dict[str, tuple[OnlineConfig, str]]:
    changes = {
        "no_recent_error": {"recent_error": False},
        "no_fundamentals": {"fundamental": 0.0},
        "no_historical_prior": {"prior_strength": 0.0, "prior": "uniform"},
        "no_drift_response": {"drift_response": False},
        "no_switch_penalty": {"penalty": 0.0},
        "no_hysteresis": {"hysteresis": 0.0},
        "no_smoothing": {"smoothing": 1.0},
    }
    return {
        f"{label}_{kind}": (_update(base, **edit), kind)
        for (label, edit), kind in product(changes.items(), ("hard", "soft"))
    }


def _pair_scores(result: dict[str, pd.DataFrame]) -> pd.DataFrame:
    scored = result["forecasts"].merge(
        result["scored_outcomes"][["forecast_id", "actual_price"]], on="forecast_id"
    )
    scored = scored.dropna(subset=["actual_price", "predicted_price_eur_mwh"]).copy()
    scored["absolute_error"] = (scored["actual_price"] - scored["predicted_price_eur_mwh"]).abs()
    return scored


def select_validation_settings(issuance, outcomes, start, end, experiment):
    base = experiment.online
    grid = sensitivity_specs(base) if experiment.sensitivity else {"default": base}
    specs = {
        f"{name}/{kind}": (option, kind)
        for (name, option), kind in product(grid.items(), ("hard", "soft"))
    }
    errors, diagnostics = [], []
    for label in grid:
        candidates = {key: specs[key] for key in (f"{label}/hard", f"{label}/soft")}
        replay = walk_forward(
            issuance, outcomes, start=start, end=end, config=base, selected_policies=candidates
        )
        scored = _pair_scores(replay)
        errors.append(
            scored.loc[scored["strategy_id"].isin(candidates)].pivot(
                index="forecast_id", columns="strategy_id", values="absolute_error"
            )
        )
        decision = replay["decisions"]
        switch = (
            decision["previous_expert"].notna()
            & decision["selected_expert"].notna()
            & decision["previous_expert"].ne(decision["selected_expert"])
        )
        behavior = (
            decision.assign(switch=switch)
            .groupby("strategy_id")
            .agg(
                switching_share=("switch", "mean"),
                mean_turnover=("weight_turnover", "mean"),
                mean_entropy=("weight_entropy", "mean"),
                drift_active_share=("drift_alert", "mean"),
            )
        )
        timing = (
            _drift_study(
                replay["forecasts"], decision, replay["scored_outcomes"], candidates.keys()
            )
            .groupby("strategy_id")["response_minutes"]
            .mean()
            .rename("mean_alert_response_minutes")
        )
        diagnostics.append(
            behavior.join(timing).reset_index().merge(replay["runtime"], on="strategy_id")
        )
    paired = pd.concat(errors, axis=1).reindex(columns=list(specs)).dropna()
    if len(paired) < experiment.minimum_validation_labels:
        raise ValueError("insufficient common validation outcomes for sensitivity selection")
    ranking = paired.mean().sort_values(kind="stable")
    best = str(ranking.index[0])
    summary = (
        ranking.rename("mae").to_frame().assign(paired_n=len(paired)).rename_axis("strategy_id")
    )
    summary = summary.reset_index().merge(pd.concat(diagnostics), on="strategy_id")
    # Freeze mechanisms independently so a selected Hedge setting remains visible as a candidate.
    return specs[best], best, summary


def evaluate_replay(
    result: dict[str, pd.DataFrame], config: ExperimentConfig, *, comparisons=PRIMARY
):
    data = result["inputs"].merge(result["scored_outcomes"], on="forecast_id", how="left")
    wide = result["forecasts"].pivot(
        index="forecast_id", columns="strategy_id", values="predicted_price_eur_mwh"
    )
    data = data.join(wide, on="forecast_id")
    diag = oracle(data)
    data = data.join(
        diag.set_index("forecast_id")[["oracle_prediction", "oracle_expert"]], on="forecast_id"
    )
    models = [*wide.columns, *EXPERT_PREDICTIONS, "oracle_prediction"]
    regimes = data[["forecast_id"]].copy()
    for expert in EXPERT_NAMES:
        regimes[expert] = data[f"{expert}_relevance"].ge(config.relevance_threshold)
    if "high_residual_load" in data:
        regimes["high_residual_load"] = data["high_residual_load"].eq(True)
    if "extreme_low" not in data:
        data["extreme_low"] = data["extreme_high"] = np.nan
    groups = {"overall": data, **{k: data.loc[regimes[k]] for k in regimes if k != "forecast_id"}}
    if "fold" in data:
        groups.update({f"fold:{n}": d for n, d in data.groupby("fold")})
    metric_rows, tests = [], []
    for name, group in groups.items():
        for model in models:
            row = metrics(group, model, seed=config.seed, draws=config.bootstrap_draws)
            valid = group.dropna(subset=["actual_price", model])
            actual = valid["actual_price"]
            prediction = valid[model]
            row.update(
                true_negative_prices=int(((actual < 0) & (prediction < 0)).sum()),
                false_negative_price_alerts=int(((actual >= 0) & (prediction < 0)).sum()),
                missed_negative_prices=int(((actual < 0) & (prediction >= 0)).sum()),
                true_nonnegative_prices=int(((actual >= 0) & (prediction >= 0)).sum()),
                lower_tail_bias=(prediction - actual).loc[actual < valid["extreme_low"]].mean(),
                upper_tail_bias=(prediction - actual).loc[actual > valid["extreme_high"]].mean(),
            )
            row["false_negative_price_alert_rate"] = (
                row["false_negative_price_alerts"] / len(valid) if len(valid) else np.nan
            )
            metric_rows.append({"slice": name, "strategy_id": model, **row})
        for a, b in comparisons:
            if a not in group or b not in group:
                continue
            daily = paired_days(group, a, b)
            test = diebold_mariano(daily, config.hac_lag_days)
            for block in config.block_days:
                tests.append(
                    {
                        "slice": name,
                        "strategy": a,
                        "baseline": b,
                        "block_days": block,
                        **test,
                        **block_intervals(daily, block, config.bootstrap_draws, config.seed),
                    }
                )
    significance = pd.DataFrame(tests)
    if not significance.empty:
        overall = significance.loc[significance["slice"].eq("overall")].drop_duplicates(
            ["strategy", "baseline"]
        )[["strategy", "baseline", "p_value"]]
        overall["holm_p"] = holm(overall.pop("p_value").tolist())
        significance = significance.merge(overall, on=["strategy", "baseline"], how="left")
        significance.loc[significance["slice"].ne("overall"), "holm_p"] = np.nan
    observed = result["forecasts"].merge(regimes, on="forecast_id", validate="many_to_one")
    behavior = _behavior(observed, result["decisions"], data, regimes)
    return {
        "evaluation": pd.DataFrame(metric_rows),
        "statistical_tests": significance,
        "scored": data,
        "behavior": behavior,
        "drift_event_study": _drift_study(result["forecasts"], result["decisions"], data),
    }


def _behavior(forecasts, decisions, scored, regimes):
    rows = []
    joined = forecasts.merge(
        scored[["forecast_id", "actual_price", *EXPERT_PREDICTIONS]],
        on="forecast_id",
        validate="many_to_one",
    )
    for label, selection in [
        ("overall", joined),
        *[(k, joined.loc[joined[k]]) for k in regimes if k != "forecast_id"],
    ]:
        for strategy, part in selection.groupby("strategy_id"):
            active = part["predicted_price_eur_mwh"].notna()
            part = part.loc[active]
            chosen = part["selected_expert"].value_counts(normalize=True)
            event = decisions.loc[
                decisions["strategy_id"].eq(strategy)
                & decisions["forecast_id"].isin(part["forecast_id"])
            ]
            hard = part["selected_expert"].notna().any()
            same = event["selected_expert"].eq(event["previous_expert"])
            incumbent = event["previous_expert"].notna() & event["selected_expert"].notna() & hard
            switched = int((~same & incumbent).sum())
            weights = [np.asarray(w) for w in part["expert_weights"] if w is not None]
            mean_w = np.mean(weights, axis=0) if weights else [np.nan] * len(EXPERT_NAMES)
            drift = part.merge(event[["forecast_id", "drift_alert"]], on="forecast_id", how="inner")
            loss = (drift["predicted_price_eur_mwh"] - drift["actual_price"]).abs()
            hold = []
            if hard:
                for _, stream in part.groupby("stream_id"):
                    stream = stream.sort_values(ISSUE)
                    episodes = (
                        stream["selected_expert"].ne(stream["selected_expert"].shift()).cumsum()
                    )
                    hold.extend(
                        stream.groupby(episodes)[ISSUE].agg(
                            lambda x: (x.max() - x.min()).total_seconds() / 60
                        )
                    )
            rows.append(
                {
                    "slice": label,
                    "strategy_id": strategy,
                    "n": len(part),
                    "switches": switched,
                    "stability": 1 - switched / int(incumbent.sum()) if incumbent.any() else np.nan,
                    "average_observed_holding_minutes": np.mean(hold) if hold else np.nan,
                    "mean_weight_turnover": (
                        switched / int(incumbent.sum()) if incumbent.any() else np.nan
                    )
                    if hard
                    else event["weight_turnover"].mean(),
                    "mean_weight_entropy": 0.0 if hard else event["weight_entropy"].mean(),
                    "drift_alert_share": event["drift_alert"].mean(),
                    "mean_expert_disagreement": part[list(EXPERT_PREDICTIONS)].std(axis=1).mean(),
                    "mae_during_drift": loss.loc[drift["drift_alert"]].mean(),
                    "mae_outside_drift": loss.loc[~drift["drift_alert"]].mean(),
                    **{f"share_{k}": chosen.get(k, 0.0) for k in EXPERT_NAMES},
                    **{f"weight_{k}": v for k, v in zip(EXPERT_NAMES, mean_w, strict=True)},
                }
            )
    return pd.DataFrame(rows)


def _drift_study(forecasts, decisions, scored, strategies=("B14", "B15")):
    rows = []
    for strategy in strategies:
        d = decisions.loc[decisions["strategy_id"].eq(strategy)]
        f = forecasts.loc[forecasts["strategy_id"].eq(strategy)]
        joined = f.merge(d[["forecast_id", "drift_alert"]], on="forecast_id").merge(
            scored[["forecast_id", "actual_price"]], on="forecast_id"
        )
        for _, stream in joined.groupby("stream_id"):
            stream = stream.sort_values(ISSUE).reset_index(drop=True)
            hard = stream["selected_expert"].notna().any()
            active = stream["drift_alert"]
            onsets = stream.index[active & ~active.shift(fill_value=False)]
            err = (stream["predicted_price_eur_mwh"] - stream["actual_price"]).abs()
            for idx in onsets:
                start = stream.loc[idx, ISSUE]
                span = pd.Timedelta(hours=3)
                post = (stream[ISSUE] >= start) & (stream[ISSUE] < start + span)
                pre = (stream[ISSUE] < start) & (stream[ISSUE] >= start - span)
                response = None
                if idx:
                    prior = stream.loc[idx - 1]
                    for future in stream.loc[post].itertuples(index=False):
                        if hard:
                            changed = (
                                prior["selected_expert"] is not None
                                and future.selected_expert is not None
                                and future.selected_expert != prior["selected_expert"]
                            )
                        else:
                            weight = prior["expert_weights"]
                            changed = (
                                weight is not None
                                and future.expert_weights is not None
                                and 0.5 * np.abs(np.asarray(weight) - future.expert_weights).sum()
                                >= 0.25
                            )
                        if changed:
                            response = (future.forecast_issued_at - start).total_seconds() / 60
                            break
                rows.append(
                    {
                        "strategy_id": strategy,
                        "alert_onset": start,
                        "response_minutes": response,
                        "censored": response is None,
                        "prior_n": int(err.loc[pre].count()),
                        "following_n": int(err.loc[post].count()),
                        "prior_mae": err.loc[pre].mean(),
                        "following_mae": err.loc[post].mean(),
                    }
                )
    return pd.DataFrame(
        rows,
        columns=[
            "strategy_id",
            "alert_onset",
            "response_minutes",
            "censored",
            "prior_n",
            "following_n",
            "prior_mae",
            "following_mae",
        ],
    )


def ablation_results(
    issuance,
    outcomes,
    start: datetime,
    end: datetime,
    base: OnlineConfig,
    variants: pd.DataFrame | None = None,
):
    full = _update(base, drift_response=True)
    policies_run = {
        "complete_hard": (full, "hard"),
        "complete_soft": (full, "soft"),
        **ablation_specs(full),
    }
    main = walk_forward(
        issuance, outcomes, start=start, end=end, config=base, selected_policies=policies_run
    )
    reference = _pair_scores(main)
    runs = [_ablation_summary(main, policies_run, reference)]
    alternatives = {}
    if variants is not None and not variants.empty:
        for variant in ("weighting_only_full", "full_unweighted", "alpha_0"):
            available = (
                variants.loc[variants["variant"].eq(variant)]
                .pivot(index="forecast_id", columns="expert", values="prediction")
                .add_suffix("_prediction")
            )
            if set(EXPERT_PREDICTIONS) <= set(available):
                alternatives[variant] = issuance.drop(columns=list(EXPERT_PREDICTIONS)).join(
                    available, on="forecast_id"
                )
    cloned = issuance.copy()
    for c in EXPERT_PREDICTIONS:
        cloned[c] = cloned["full_xgboost_prediction"]
    alternatives["identical_full_feature_experts"] = cloned
    for variant, frame in alternatives.items():
        policy = {f"{variant}_{kind}": (full, kind) for kind in ("hard", "soft")}
        replay = walk_forward(
            frame, outcomes, start=start, end=end, config=base, selected_policies=policy
        )
        runs.append(_ablation_summary(replay, policy, reference))
    return pd.concat(runs, ignore_index=True)


def _ablation_summary(result, candidates, reference):
    scores = _pair_scores(result)
    scores = scores.loc[scores["strategy_id"].isin(candidates)]
    scores["mode"] = scores["strategy_id"].str.rsplit("_", n=1).str[-1]
    reference = reference.loc[
        reference["strategy_id"].isin(["complete_hard", "complete_soft"]),
        ["forecast_id", "strategy_id", "absolute_error"],
    ]
    reference = reference.assign(mode=reference["strategy_id"].str.rsplit("_", n=1).str[-1])
    scores = scores.merge(
        reference.drop(columns="strategy_id").rename(columns={"absolute_error": "reference_error"}),
        on=["forecast_id", "mode"],
        validate="many_to_one",
    )
    scores = (
        scores.merge(result["inputs"][["forecast_id", "fold"]], on="forecast_id")
        if ("fold" in result["inputs"])
        else scores.assign(fold=0)
    )
    decisions = result["decisions"]
    switches = (
        decisions["selected_expert"].notna()
        & decisions["previous_expert"].notna()
        & (decisions["selected_expert"] != decisions["previous_expert"])
    )
    usage = (
        decisions.assign(switched=switches)
        .groupby("strategy_id")
        .agg(
            switches=("switched", "sum"),
            mean_turnover=("weight_turnover", "mean"),
        )
        .reset_index()
    )
    report = (
        scores.groupby(["strategy_id", "fold"], as_index=False)
        .agg(
            n=("absolute_error", "size"),
            mae=("absolute_error", "mean"),
            complete_mae=("reference_error", "mean"),
        )
        .merge(usage, on="strategy_id")
        .merge(result["runtime"], on="strategy_id")
    )
    report["mae_difference"] = report["mae"] - report["complete_mae"]
    report["relative_improvement"] = -report["mae_difference"] / report["complete_mae"].where(
        report["complete_mae"] > 0
    )
    return report
