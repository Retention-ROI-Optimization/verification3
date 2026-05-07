from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.optimization.policy import build_intensity_action_candidates, normalize


STRATEGY_BY_SEGMENT = {
    'High Value-Persuadables': {'strategy_name': 'VIP concierge + personalized offer', 'strategy_cost': 30000.0, 'strategy_effect_multiplier': 1.15},
    'High Value-Sure Things': {'strategy_name': 'Loyalty touchpoint', 'strategy_cost': 8000.0, 'strategy_effect_multiplier': 0.15},
    'High Value-Lost Causes': {'strategy_name': 'Deep-dive outreach', 'strategy_cost': 12000.0, 'strategy_effect_multiplier': 0.10},
    'Low Value-Persuadables': {'strategy_name': 'Coupon campaign', 'strategy_cost': 7000.0, 'strategy_effect_multiplier': 0.85},
    'Low Value-Lost Causes': {'strategy_name': 'No Action', 'strategy_cost': 0.0, 'strategy_effect_multiplier': 0.0},
    'Low Value-Sure Things': {'strategy_name': 'Light reminder', 'strategy_cost': 3000.0, 'strategy_effect_multiplier': 0.05},
    'New Customers': {'strategy_name': 'Onboarding sequence', 'strategy_cost': 5000.0, 'strategy_effect_multiplier': 0.20},
}


@dataclass
class PolicySelection:
    budget: int
    candidates: pd.DataFrame
    selected: pd.DataFrame
    summary: dict[str, Any]



def _series(df: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column not in df.columns:
        return pd.Series([float(default)] * len(df), index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors='coerce').fillna(float(default))



def _clip01(series: pd.Series | np.ndarray | list[float]) -> pd.Series:
    values = pd.Series(series)
    return pd.to_numeric(values, errors='coerce').fillna(0.0).clip(lower=0.0, upper=1.0)



def _logistic(x: pd.Series | np.ndarray) -> np.ndarray:
    values = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-values))



def compute_uplift_score(frame: pd.DataFrame, *, scenario_family: str) -> pd.Series:
    coupon_affinity = _clip01(_series(frame, 'coupon_affinity'))
    price_sensitivity = _clip01(_series(frame, 'price_sensitivity'))
    treatment_lift = _series(frame, 'treatment_lift_base')
    coupon_open_rate = _clip01(_series(frame, 'coupon_open_rate_30d'))
    coupon_response_change = _series(frame, 'coupon_response_change_rate').clip(lower=-1.0, upper=2.0)
    cart_conversion = _series(frame, 'cart_to_purchase_rate_30d').clip(lower=0.0)
    fatigue = normalize(_series(frame, 'discount_pressure_score', default=0.0)).clip(0.0, 1.0)
    brand_sensitivity = normalize(_series(frame, 'brand_sensitivity', default=0.0)).clip(0.0, 1.0)
    support_pressure = normalize(_series(frame, 'support_contact_30d', default=0.0)).clip(0.0, 1.0)

    uplift = (
        0.22 * coupon_affinity
        + 0.18 * _clip01(coupon_open_rate)
        + 0.16 * np.tanh(coupon_response_change)
        + 0.15 * np.tanh(treatment_lift * 2.5)
        + 0.10 * np.tanh(cart_conversion)
        - 0.18 * price_sensitivity
        - 0.14 * fatigue
        - 0.08 * brand_sensitivity
    )

    if scenario_family == 'complaint-heavy':
        uplift = uplift - 0.05 * support_pressure
    elif scenario_family == 'promotion-heavy':
        uplift = uplift + 0.04 * coupon_affinity - 0.03 * fatigue
    elif scenario_family == 'dormancy-heavy':
        uplift = uplift - 0.03 * normalize(_series(frame, 'inactivity_days')).clip(0.0, 1.0)
    elif scenario_family == 'seasonal-shift':
        uplift = uplift + 0.02 * _clip01(_series(frame, 'weekend_activity_ratio'))

    return pd.Series(np.clip(uplift, -0.15, 0.40), index=frame.index, dtype=float)



def compute_predicted_clv(frame: pd.DataFrame) -> pd.Series:
    monetary_90d = _series(frame, 'monetary_90d')
    monetary_30d = _series(frame, 'monetary_30d')
    frequency_90d = _series(frame, 'frequency_90d')
    avg_order_value = _series(frame, 'avg_order_value_90d')
    customer_age_days = _series(frame, 'customer_age_days')
    active_days = _series(frame, 'active_days_30d')
    recency_days = _series(frame, 'recency_days')

    retention_potential = (1.25 + 0.40 * normalize(active_days) - 0.20 * normalize(recency_days)).clip(lower=0.50, upper=1.60)
    clv = (
        monetary_90d * (2.4 + 0.6 * retention_potential)
        + monetary_30d * 1.1
        + frequency_90d * np.maximum(avg_order_value, 15000.0) * 0.55
        + customer_age_days * 12.0
    )
    return pd.Series(np.clip(clv, 15000.0, None), index=frame.index, dtype=float)



def compute_survival_predictions(frame: pd.DataFrame, churn_probability: pd.Series, *, horizon_days: int = 90) -> pd.DataFrame:
    churn_prob = _clip01(churn_probability)
    inactivity = _series(frame, 'inactivity_days').clip(lower=0.0)
    purchase_anomaly = _series(frame, 'purchase_cycle_anomaly').clip(lower=0.0)
    visit_drop = _series(frame, 'visit_change_rate_14d').clip(lower=-1.0, upper=2.0)
    purchase_drop = _series(frame, 'purchase_change_rate_14d').clip(lower=-1.0, upper=2.0)
    support_pressure = normalize(_series(frame, 'support_contact_30d')).clip(0.0, 1.0)

    hazard = (
        0.9 * churn_prob
        + 0.25 * normalize(inactivity).clip(0.0, 1.0)
        + 0.20 * normalize(purchase_anomaly).clip(0.0, 1.0)
        + 0.12 * (-visit_drop).clip(lower=0.0)
        + 0.12 * (-purchase_drop).clip(lower=0.0)
        + 0.08 * support_pressure
    ).clip(lower=0.01)

    median_days = np.clip(np.round(horizon_days * (1.15 - hazard)), 1, horizon_days)
    median_days = pd.Series(median_days, index=frame.index, dtype=float)
    scale = median_days / np.log(2.0)
    survival_14d = np.exp(-14.0 / np.maximum(scale, 1.0))
    survival_30d = np.exp(-30.0 / np.maximum(scale, 1.0))
    survival_60d = np.exp(-60.0 / np.maximum(scale, 1.0))

    risk_percentile = pd.Series(churn_prob.rank(pct=True, method='average').to_numpy(), index=frame.index, dtype=float)
    risk_group = pd.cut(risk_percentile, bins=[-np.inf, 0.33, 0.66, np.inf], labels=['Low risk', 'Mid risk', 'High risk']).astype(str)

    return pd.DataFrame(
        {
            'customer_id': pd.to_numeric(frame['customer_id'], errors='coerce').astype(int),
            'predicted_hazard_ratio': hazard.round(6),
            'predicted_median_time_to_churn_days': median_days.round(0).astype(int),
            'risk_percentile': risk_percentile.round(6),
            'risk_group': risk_group,
            'survival_prob_14d': np.clip(survival_14d, 0.0, 1.0),
            'survival_prob_30d': np.clip(survival_30d, 0.0, 1.0),
            'survival_prob_60d': np.clip(survival_60d, 0.0, 1.0),
        }
    )



def assign_customer_segment(frame: pd.DataFrame, uplift_score: pd.Series, predicted_clv: pd.Series) -> tuple[pd.Series, pd.Series]:
    high_value_cut = float(predicted_clv.quantile(0.70)) if len(predicted_clv) else 0.0
    is_high_value = predicted_clv >= high_value_cut

    uplift_segment = np.select(
        [
            uplift_score >= 0.08,
            (uplift_score >= -0.01) & (uplift_score < 0.08),
            uplift_score < -0.01,
        ],
        ['Persuadables', 'Sure Things', 'Lost Causes'],
        default='Sure Things',
    )
    new_customer = _series(frame, 'customer_age_days') < 45
    customer_segment = np.where(
        new_customer,
        'New Customers',
        np.where(
            is_high_value,
            np.where(uplift_segment == 'Persuadables', 'High Value-Persuadables', np.where(uplift_segment == 'Sure Things', 'High Value-Sure Things', 'High Value-Lost Causes')),
            np.where(uplift_segment == 'Persuadables', 'Low Value-Persuadables', np.where(uplift_segment == 'Sure Things', 'Low Value-Sure Things', 'Low Value-Lost Causes')),
        ),
    )
    return pd.Series(customer_segment, index=frame.index, dtype=object), pd.Series(uplift_segment, index=frame.index, dtype=object)



def prepare_engine_frame(
    fresh_features: pd.DataFrame,
    churn_scores: pd.Series,
    *,
    scenario_family: str,
    decision_date: str | pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = fresh_features.copy()
    frame['customer_id'] = pd.to_numeric(frame['customer_id'], errors='coerce').astype(int)
    churn_aligned = churn_scores.reindex(frame['customer_id']).fillna(churn_scores.mean() if len(churn_scores) else 0.5)
    frame['churn_probability'] = _clip01(churn_aligned.to_numpy())
    frame['scenario_family'] = scenario_family
    frame['decision_date'] = str(pd.Timestamp(decision_date).date())
    frame['discount_pressure_score'] = (
        _series(frame, 'coupon_cost_30d') / 10000.0
        + 0.60 * normalize(_series(frame, 'coupon_open_30d')).clip(0.0, 1.0)
        + 0.50 * normalize(_series(frame, 'support_contact_30d')).clip(0.0, 1.0)
    ).clip(lower=0.0)

    uplift_score = compute_uplift_score(frame, scenario_family=scenario_family)
    predicted_clv = compute_predicted_clv(frame)
    customer_segment, uplift_segment = assign_customer_segment(frame, uplift_score=uplift_score, predicted_clv=predicted_clv)
    survival_predictions = compute_survival_predictions(frame, churn_probability=frame['churn_probability'])

    frame['uplift_score'] = uplift_score.round(6)
    frame['predicted_clv_12m'] = predicted_clv.round(2)
    frame['clv'] = frame['predicted_clv_12m']
    frame['customer_segment'] = customer_segment
    frame['uplift_segment'] = uplift_segment
    frame['base_expected_revenue'] = (predicted_clv * uplift_score.clip(lower=0.0)).round(2)
    frame['expected_incremental_profit'] = (frame['base_expected_revenue'] * (1.0 - 0.12 * normalize(frame['discount_pressure_score']).clip(0.0, 1.0))).round(2)

    strategy_df = pd.DataFrame.from_dict(STRATEGY_BY_SEGMENT, orient='index').reset_index().rename(columns={'index': 'customer_segment'})
    frame = frame.merge(strategy_df, on='customer_segment', how='left')
    frame['strategy_name'] = frame['strategy_name'].fillna('Generic retention offer')
    frame['strategy_cost'] = _series(frame, 'strategy_cost').clip(lower=0.0)
    frame['strategy_effect_multiplier'] = _series(frame, 'strategy_effect_multiplier', default=1.0).clip(lower=0.0)
    return frame, survival_predictions



def _greedy_select(candidates: pd.DataFrame, budget: int) -> pd.DataFrame:
    if candidates.empty or budget <= 0:
        return candidates.head(0).copy()

    ranked = candidates.copy()
    ranked = ranked[ranked['coupon_cost'] > 0].copy()
    ranked = ranked[ranked['expected_incremental_profit'] > 0].copy()
    ranked = ranked.sort_values(
        ['priority_score', 'expected_incremental_profit', 'expected_roi', 'timing_urgency_score', 'customer_id', 'coupon_cost'],
        ascending=[False, False, False, False, True, True],
    )

    selected_rows: list[dict[str, Any]] = []
    used_customers: set[int] = set()
    spent = 0.0
    for row in ranked.itertuples(index=False):
        cid = int(getattr(row, 'customer_id'))
        cost = float(getattr(row, 'coupon_cost', 0.0))
        if cid in used_customers:
            continue
        if spent + cost > float(budget):
            continue
        used_customers.add(cid)
        spent += cost
        selected_rows.append(row._asdict())
    if not selected_rows:
        return ranked.head(0).copy()
    return pd.DataFrame(selected_rows)



def run_policy_selection(
    *,
    fresh_features: pd.DataFrame,
    churn_scores: pd.Series,
    budget: int,
    scenario_family: str,
    decision_date: str | pd.Timestamp,
    use_learned_dose_response: bool = False,
) -> PolicySelection:
    engine_frame, survival_predictions = prepare_engine_frame(
        fresh_features=fresh_features,
        churn_scores=churn_scores,
        scenario_family=scenario_family,
        decision_date=decision_date,
    )
    candidates = build_intensity_action_candidates(
        engine_frame,
        survival_predictions=survival_predictions,
        use_learned_dose_response=use_learned_dose_response,
    )
    selected = _greedy_select(candidates, budget=budget)
    total_profit = float(selected['expected_incremental_profit'].sum()) if len(selected) else 0.0
    total_spent = float(selected['coupon_cost'].sum()) if len(selected) else 0.0
    summary = {
        'budget': int(budget),
        'num_selected': int(len(selected)),
        'policy_value': round(total_profit, 6),
        'spent': round(total_spent, 6),
        'avg_selected_churn_probability': round(float(selected['churn_probability'].mean()) if len(selected) else 0.0, 6),
        'avg_selected_uplift_score': round(float(selected['uplift_score'].mean()) if len(selected) else 0.0, 6),
        'avg_intervention_window_days': round(float(selected['intervention_window_days'].mean()) if len(selected) else 0.0, 6),
    }
    return PolicySelection(budget=int(budget), candidates=candidates, selected=selected, summary=summary)



def compute_policy_comparison_metrics(
    *,
    fresh_selection: PolicySelection,
    candidate_selection: PolicySelection,
    latency_days: int,
) -> dict[str, Any]:
    fresh_ids = set(pd.to_numeric(fresh_selection.selected.get('customer_id', pd.Series(dtype=float)), errors='coerce').dropna().astype(int).tolist())
    cand_ids = set(pd.to_numeric(candidate_selection.selected.get('customer_id', pd.Series(dtype=float)), errors='coerce').dropna().astype(int).tolist())
    overlap = len(fresh_ids & cand_ids) / max(len(fresh_ids), 1)

    high_risk_cut = float(fresh_selection.candidates['churn_probability'].quantile(0.75)) if len(fresh_selection.candidates) else 1.0
    high_risk_fresh = set(
        pd.to_numeric(
            fresh_selection.selected.loc[fresh_selection.selected['churn_probability'] >= high_risk_cut, 'customer_id'],
            errors='coerce',
        ).dropna().astype(int).tolist()
    ) if len(fresh_selection.selected) else set()
    missed_at_risk = len(high_risk_fresh - cand_ids) / max(len(high_risk_fresh), 1)

    if len(candidate_selection.selected):
        window_miss = float((pd.to_numeric(candidate_selection.selected['intervention_window_days'], errors='coerce').fillna(999) <= int(latency_days)).mean())
    else:
        window_miss = 0.0

    fresh_value = float(fresh_selection.summary['policy_value'])
    cand_value = float(candidate_selection.summary['policy_value'])
    stale_regret = fresh_value - cand_value
    relative_loss = stale_regret / max(abs(fresh_value), 1.0)

    return {
        'policy_value': round(cand_value, 6),
        'fresh_policy_value': round(fresh_value, 6),
        'stale_regret': round(stale_regret, 6),
        'relative_loss': round(relative_loss, 6),
        'target_overlap': round(float(overlap), 6),
        'missed_at_risk': round(float(missed_at_risk), 6),
        'window_miss_rate': round(float(window_miss), 6),
        'selected_customers': int(len(candidate_selection.selected)),
    }






def _refresh_priority(*, stale_aligned: pd.Series, fresh_scores: pd.Series, fresh_features: pd.DataFrame, stale_selection: PolicySelection | None = None) -> pd.Series:
    stale = pd.to_numeric(stale_aligned, errors='coerce').fillna(0.0)
    fresh = pd.to_numeric(fresh_scores.reindex(stale.index), errors='coerce').fillna(stale)
    abs_delta = (fresh - stale).abs()
    risk_level = np.maximum(fresh.to_numpy(dtype=float), stale.to_numpy(dtype=float))
    switch = ((fresh >= 0.50) != (stale >= 0.50)).astype(float)
    priority = pd.Series(abs_delta.to_numpy(dtype=float) * (0.65 + risk_level) + 0.10 * switch, index=stale.index)
    if 'customer_id' in fresh_features.columns:
        ff = fresh_features.copy()
        ff['customer_id'] = pd.to_numeric(ff['customer_id'], errors='coerce').astype('Int64')
        cols = [c for c in ['monetary_90d','monetary_30d','avg_order_value_90d','frequency_90d','customer_age_days'] if c in ff.columns]
        if cols:
            vp = pd.Series(0.0, index=ff.index, dtype=float)
            for c in cols:
                vp += normalize(pd.to_numeric(ff[c], errors='coerce').fillna(0.0)).clip(0.0, 1.0)
            mp = pd.Series(normalize(vp).clip(0,1).to_numpy(dtype=float), index=ff['customer_id'].astype(int)).groupby(level=0).max()
            priority = priority + 0.08 * mp.reindex(priority.index).fillna(0.0)
    if stale_selection is not None and len(stale_selection.candidates):
        cand = stale_selection.candidates[['customer_id','expected_incremental_profit']].copy()
        cand['customer_id'] = pd.to_numeric(cand['customer_id'], errors='coerce').astype('Int64')
        cand['expected_incremental_profit'] = pd.to_numeric(cand['expected_incremental_profit'], errors='coerce').fillna(0.0)
        cand = cand.dropna(subset=['customer_id'])
        if not cand.empty:
            mp = cand.groupby(cand['customer_id'].astype(int))['expected_incremental_profit'].max()
            priority = priority + 0.12 * normalize(mp).reindex(priority.index).fillna(0.0)
    return pd.to_numeric(priority, errors='coerce').fillna(0.0)


def _cap_refresh_ids(candidate_ids: set[int], *, priority: pd.Series, population_size: int, cap_share: float | None) -> set[int]:
    cleaned = set(pd.Index(list(candidate_ids)).dropna().astype(int).tolist()) if candidate_ids else set()
    if not cleaned:
        return set()
    if cap_share is None:
        cap_k = len(cleaned)
    else:
        cap = max(0.0, min(float(cap_share), 1.0))
        cap_k = int(np.floor(max(int(population_size), 0) * cap))
        if cap > 0 and cap_k == 0 and population_size > 0:
            cap_k = 1
    if cap_k <= 0:
        return set()
    if len(cleaned) <= cap_k:
        return cleaned
    ranked = priority.reindex(list(cleaned)).fillna(0.0).sort_values(ascending=False)
    return set(pd.Index(ranked.index[:cap_k]).astype(int).tolist())


def matched_reoptimization_policy(
    *,
    stale_scores: pd.Series,
    fresh_scores: pd.Series,
    fresh_features: pd.DataFrame,
    budget: int,
    scenario_family: str,
    decision_date: str | pd.Timestamp,
    reopt_ids: set[int],
    use_learned_dose_response: bool = False,
) -> tuple[PolicySelection, dict[str, Any]]:
    stale_aligned = stale_scores.reindex(fresh_scores.index).fillna(stale_scores.mean() if len(stale_scores) else 0.5)
    if not reopt_ids:
        baseline_selection = run_policy_selection(
            fresh_features=fresh_features,
            churn_scores=stale_aligned,
            budget=budget,
            scenario_family=scenario_family,
            decision_date=decision_date,
            use_learned_dose_response=use_learned_dose_response,
        )
        return baseline_selection, {'reoptimized_customers': 0, 'optimization_call_ratio': 0.0}

    refreshed_scores = stale_aligned.copy()
    valid_ids = [cid for cid in reopt_ids if cid in refreshed_scores.index]
    if valid_ids:
        refreshed_scores.loc[valid_ids] = fresh_scores.loc[valid_ids]
    selection = run_policy_selection(
        fresh_features=fresh_features,
        churn_scores=refreshed_scores,
        budget=budget,
        scenario_family=scenario_family,
        decision_date=decision_date,
        use_learned_dose_response=use_learned_dose_response,
    )
    return selection, {
        'reoptimized_customers': int(len(valid_ids)),
        'optimization_call_ratio': round(len(valid_ids) / max(len(fresh_scores), 1), 6),
    }


def select_random_reopt_ids(
    customer_ids: pd.Index | pd.Series | list[int],
    *,
    k: int,
    rng: np.random.Generator,
) -> set[int]:
    ids = pd.Index(pd.to_numeric(pd.Index(customer_ids), errors='coerce').dropna().astype(int).unique())
    if k <= 0 or len(ids) == 0:
        return set()
    k = min(int(k), len(ids))
    chosen = rng.choice(ids.to_numpy(dtype=int), size=k, replace=False)
    return set(pd.Index(chosen).astype(int).tolist())


def select_top_risk_reopt_ids(stale_scores: pd.Series, *, k: int) -> set[int]:
    if k <= 0 or len(stale_scores) == 0:
        return set()
    ranked = stale_scores.sort_values(ascending=False)
    return set(pd.Index(ranked.index[: min(int(k), len(ranked))]).astype(int).tolist())


def select_top_value_reopt_ids(stale_selection: PolicySelection, *, k: int, fallback_scores: pd.Series | None = None) -> set[int]:
    if k <= 0:
        return set()
    customer_value = pd.DataFrame()
    if len(stale_selection.candidates):
        customer_value = stale_selection.candidates[['customer_id', 'expected_incremental_profit']].copy()
        customer_value['customer_id'] = pd.to_numeric(customer_value['customer_id'], errors='coerce').astype('Int64')
        customer_value['expected_incremental_profit'] = pd.to_numeric(customer_value['expected_incremental_profit'], errors='coerce').fillna(0.0)
        customer_value = customer_value.dropna(subset=['customer_id'])
        customer_value = customer_value.groupby('customer_id', as_index=False)['expected_incremental_profit'].max()
        customer_value = customer_value.sort_values(['expected_incremental_profit', 'customer_id'], ascending=[False, True])
    top_ids: list[int] = []
    if not customer_value.empty:
        top_ids = customer_value['customer_id'].astype(int).tolist()[: int(k)]
    if len(top_ids) >= int(k) or fallback_scores is None:
        return set(top_ids)
    ranked = fallback_scores.sort_values(ascending=False)
    for cid in pd.Index(ranked.index).astype(int).tolist():
        if cid not in top_ids:
            top_ids.append(cid)
        if len(top_ids) >= int(k):
            break
    return set(top_ids[: int(k)])

def partial_reoptimization(
    *,
    stale_scores: pd.Series,
    fresh_scores: pd.Series,
    fresh_features: pd.DataFrame,
    stale_selection: PolicySelection,
    budget: int,
    scenario_family: str,
    decision_date: str | pd.Timestamp,
    score_delta_threshold: float,
    high_risk_threshold: float,
    top_share: float,
    use_learned_dose_response: bool = False,
) -> tuple[PolicySelection, dict[str, Any]]:
    stale_aligned = stale_scores.reindex(fresh_scores.index).fillna(stale_scores.mean() if len(stale_scores) else 0.5)
    fresh_aligned = fresh_scores.reindex(stale_aligned.index).fillna(stale_aligned)
    abs_delta = (fresh_aligned - stale_aligned).abs().fillna(0.0)
    moved_enough = abs_delta >= float(score_delta_threshold)
    high_risk = (fresh_aligned >= float(high_risk_threshold)) | (stale_aligned >= float(high_risk_threshold))
    candidate_ids = set(pd.Index(stale_aligned.index[moved_enough | high_risk]).astype(int).tolist())
    priority = _refresh_priority(stale_aligned=stale_aligned, fresh_scores=fresh_aligned, fresh_features=fresh_features, stale_selection=stale_selection)
    reopt_ids = _cap_refresh_ids(candidate_ids, priority=priority, population_size=len(fresh_aligned), cap_share=top_share)

    if not reopt_ids:
        return stale_selection, {'reoptimized_customers': 0, 'optimization_call_ratio': 0.0, 'candidate_customers_before_cap': int(len(candidate_ids)), 'refresh_cap_share': float(top_share), 'method': 'partial', 'reoptimized_customer_ids': []}

    refreshed_scores = stale_aligned.copy()
    valid_ids = [cid for cid in reopt_ids if cid in fresh_aligned.index]
    refreshed_scores.loc[valid_ids] = fresh_aligned.loc[valid_ids]
    partial_selection = run_policy_selection(fresh_features=fresh_features, churn_scores=refreshed_scores, budget=budget, scenario_family=scenario_family, decision_date=decision_date, use_learned_dose_response=use_learned_dose_response)
    base_value = float(stale_selection.summary['policy_value'])
    partial_value = float(partial_selection.summary['policy_value'])
    metadata = {'reoptimized_customers': int(len(valid_ids)), 'optimization_call_ratio': round(len(valid_ids) / max(len(fresh_aligned), 1), 6), 'candidate_customers_before_cap': int(len(candidate_ids)), 'refresh_cap_share': float(top_share), 'value_gain_vs_stale': round(partial_value - base_value, 6), 'method': 'partial', 'reoptimized_customer_ids': sorted(int(x) for x in valid_ids)}
    return partial_selection, metadata


# ═══════════════════════════════════════════════════════════════════
#  Conformal Risk Control  &  Uncertainty-based refresh
# ═══════════════════════════════════════════════════════════════════

def compute_conformal_quantile(
    residuals: np.ndarray,
    alpha: float,
) -> float:
    """Split-conformal quantile with finite-sample correction.

    Given calibration residuals R_1 … R_n and miscoverage level α,
    returns q̂ = Quantile(R; ⌈(n+1)(1−α)⌉ / n) which guarantees
    P(|s_fresh − s_stale| ≤ q̂) ≥ 1 − α marginally.
    """
    residuals = np.asarray(residuals, dtype=float)
    n = len(residuals)
    if n == 0:
        return 1.0
    level = min(np.ceil((n + 1) * (1.0 - float(alpha))) / n, 1.0)
    return float(np.quantile(residuals, level))


def conformal_partial_reoptimization(
    *,
    stale_scores: pd.Series,
    fresh_scores: pd.Series,
    fresh_features: pd.DataFrame,
    stale_selection: PolicySelection,
    budget: int,
    scenario_family: str,
    decision_date: str | pd.Timestamp,
    conformal_q_hat: float,
    high_risk_threshold: float = 0.80,
    refresh_call_cap: float | None = None,
    use_learned_dose_response: bool = False,
) -> tuple[PolicySelection, dict[str, Any]]:
    stale_aligned = stale_scores.reindex(fresh_scores.index).fillna(stale_scores.mean() if len(stale_scores) else 0.5)
    fresh_aligned = fresh_scores.reindex(stale_aligned.index).fillna(stale_aligned)
    delta = (fresh_aligned - stale_aligned).abs().fillna(0.0)
    candidate_ids = set(pd.Index(stale_aligned.index[(delta > float(conformal_q_hat)) | (fresh_aligned >= float(high_risk_threshold)) | (stale_aligned >= float(high_risk_threshold))]).astype(int).tolist())
    priority = _refresh_priority(stale_aligned=stale_aligned, fresh_scores=fresh_aligned, fresh_features=fresh_features, stale_selection=stale_selection)
    reopt_ids = _cap_refresh_ids(candidate_ids, priority=priority, population_size=len(fresh_aligned), cap_share=refresh_call_cap)
    if not reopt_ids:
        return stale_selection, {'reoptimized_customers': 0, 'optimization_call_ratio': 0.0, 'candidate_customers_before_cap': int(len(candidate_ids)), 'refresh_cap_share': None if refresh_call_cap is None else float(refresh_call_cap), 'conformal_q_hat': round(conformal_q_hat, 6), 'method': 'conformal', 'reoptimized_customer_ids': []}
    refreshed_scores = stale_aligned.copy(); valid_ids = [cid for cid in reopt_ids if cid in fresh_aligned.index]
    refreshed_scores.loc[valid_ids] = fresh_aligned.loc[valid_ids]
    selection = run_policy_selection(fresh_features=fresh_features, churn_scores=refreshed_scores, budget=budget, scenario_family=scenario_family, decision_date=decision_date, use_learned_dose_response=use_learned_dose_response)
    return selection, {'reoptimized_customers': int(len(valid_ids)), 'optimization_call_ratio': round(len(valid_ids) / max(len(fresh_aligned), 1), 6), 'candidate_customers_before_cap': int(len(candidate_ids)), 'refresh_cap_share': None if refresh_call_cap is None else float(refresh_call_cap), 'conformal_q_hat': round(conformal_q_hat, 6), 'method': 'conformal', 'reoptimized_customer_ids': sorted(int(x) for x in valid_ids)}


def hierarchical_reoptimization(
    *, stale_scores: pd.Series, fresh_scores: pd.Series, fresh_features: pd.DataFrame, stale_selection: PolicySelection, budget: int, scenario_family: str, decision_date: str | pd.Timestamp, partial_ids: set[int], conformal_q_hat: float, high_risk_threshold: float = 0.80, refresh_call_cap: float | None = None, use_learned_dose_response: bool = False,
) -> tuple[PolicySelection, dict[str, Any]]:
    stale_aligned = stale_scores.reindex(fresh_scores.index).fillna(stale_scores.mean() if len(stale_scores) else 0.5)
    fresh_aligned = fresh_scores.reindex(stale_aligned.index).fillna(stale_aligned)
    delta = (fresh_aligned - stale_aligned).abs().fillna(0.0)
    crc_ids = set(pd.Index(stale_aligned.index[(delta > float(conformal_q_hat)) | (fresh_aligned >= float(high_risk_threshold)) | (stale_aligned >= float(high_risk_threshold))]).astype(int).tolist())
    union_ids = set(int(x) for x in partial_ids) | crc_ids
    priority = _refresh_priority(stale_aligned=stale_aligned, fresh_scores=fresh_aligned, fresh_features=fresh_features, stale_selection=stale_selection)
    reopt_ids = _cap_refresh_ids(union_ids, priority=priority, population_size=len(fresh_aligned), cap_share=refresh_call_cap)
    selection, meta = matched_reoptimization_policy(stale_scores=stale_aligned, fresh_scores=fresh_aligned, fresh_features=fresh_features, budget=budget, scenario_family=scenario_family, decision_date=decision_date, reopt_ids=reopt_ids, use_learned_dose_response=use_learned_dose_response)
    meta.update({'candidate_customers_before_cap': int(len(union_ids)), 'partial_candidate_customers': int(len(partial_ids)), 'crc_candidate_customers': int(len(crc_ids)), 'refresh_cap_share': None if refresh_call_cap is None else float(refresh_call_cap), 'conformal_q_hat': round(conformal_q_hat, 6), 'method': 'hierarchical', 'reoptimized_customer_ids': sorted(int(x) for x in reopt_ids)})
    return selection, meta


def select_uncertainty_reopt_ids(
    ensemble_scores: list[pd.Series],
    *,
    k: int,
) -> set[int]:
    """Select the *k* customers with highest epistemic uncertainty.

    Epistemic uncertainty is estimated as the variance of churn
    predictions across an ensemble of models trained with different
    random seeds.
    """
    if k <= 0 or not ensemble_scores:
        return set()
    aligned = pd.DataFrame(
        {f'_m{i}': s for i, s in enumerate(ensemble_scores)},
    )
    variance = aligned.var(axis=1).fillna(0.0)
    k = min(int(k), len(variance))
    top_idx = variance.nlargest(k).index
    return set(pd.Index(top_idx).astype(int).tolist())
