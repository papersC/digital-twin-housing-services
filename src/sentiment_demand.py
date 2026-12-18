"""Citizen sentiment signal generation and sentiment-augmented demand forecasting."""

from dataclasses import dataclass
import numpy as np


@dataclass
class SentimentSignal:
    """Aggregated daily citizen sentiment vector extracted from service channels."""
    day: int
    satisfaction: float   # s_t in [-1, 1]
    urgency: float        # u_t in [0, 1]
    expectation: float    # e_t in [0, 1]
    interaction_volume: int


class SentimentDemandModel:
    """Models citizen sentiment streams and sentiment-augmented housing demand forecasts.

    Implements:
        lambda_hat_{t+h} = lambda_base_{t+h} * exp(beta_u * u_t + beta_e * e_t - beta_s * s_t)
                           + gamma_pol * delta_pi_{t+h}
    alongside static historical and telemetry-only baseline forecasters.
    """

    def __init__(
        self,
        base_daily_arrivals: float = 120.0,
        beta_u: float = 0.52,
        beta_e: float = 0.68,
        beta_s: float = 0.24,
        gamma_pol: float = 18.0,
    ) -> None:
        self.base_daily_arrivals = base_daily_arrivals
        self.beta_u = beta_u
        self.beta_e = beta_e
        self.beta_s = beta_s
        self.gamma_pol = gamma_pol

    def seasonal_baseline(self, day: int) -> float:
        """Weekly + monthly seasonality component of public housing applications."""
        weekly = 1.0 + 0.12 * np.sin(2.0 * np.pi * day / 7.0)
        monthly = 1.0 + 0.08 * np.cos(2.0 * np.pi * day / 30.0)
        return self.base_daily_arrivals * weekly * monthly

    def generate_scenario_environment(
        self,
        horizon_days: int,
        scenario: str,
        rng: np.random.Generator,
    ) -> dict:
        """Generate synthetic ground-truth arrivals, sentiment signals, and exogenous shocks.

        Citizen sentiment (expectation & urgency) acts as a realistic 3-to-5 day leading
        indicator prior to formal application surges and crisis escalations.
        """
        days = np.arange(horizon_days)
        true_arrivals = np.zeros(horizon_days, dtype=float)
        satisfaction = np.zeros(horizon_days, dtype=float)
        urgency = np.zeros(horizon_days, dtype=float)
        expectation = np.zeros(horizon_days, dtype=float)
        policy_shock = np.zeros(horizon_days, dtype=float)
        verification_degradation = np.ones(horizon_days, dtype=float)
        review_complexity = np.ones(horizon_days, dtype=float)

        for t in days:
            # Nominal baseline sentiment
            s = 0.35 + rng.normal(0.0, 0.05)
            u = 0.22 + rng.normal(0.0, 0.04)
            e = 0.18 + rng.normal(0.0, 0.04)
            pol = 0.0

            if scenario == "S1_eligibility_shift":
                # Public announcement at day 40 -> sentiment & expectation surge immediately;
                # formal eligibility expansion takes effect at day 45..85 (+55% arrivals)
                if 40 <= t < 45:
                    ramp = (t - 39) / 5.0
                    e += 0.52 * ramp
                    u += 0.28 * ramp
                    s += 0.10 * ramp
                elif 45 <= t <= 85:
                    decay = np.exp(-(t - 45) / 28.0)
                    e += 0.48 * decay
                    u += 0.35 * decay
                    s -= 0.22 * (1.0 - 0.5 * decay)
                    pol = 1.0 * decay

            elif scenario == "S2_budget_reallocation":
                # Day 70 rumor/briefing -> Day 75 shift of 25% funds from loans to rental/maintenance grants
                if 70 <= t < 75:
                    ramp = (t - 69) / 5.0
                    e += 0.40 * ramp
                    u += 0.24 * ramp
                    s -= 0.12 * ramp
                elif 75 <= t <= 120:
                    decay = np.exp(-(t - 75) / 32.0)
                    e += 0.36 * decay
                    u += 0.32 * decay
                    s -= 0.28 * decay
                    pol = 0.65 * decay
                    # Reallocation increases Review & Approval verification complexity
                    review_complexity[t] = 1.32

            elif scenario == "S3_compound_crisis":
                # Day 106 early citizen distress / urgent relief chatter ->
                # Day 110..128 regional relief surge (+75% demand) + Day 110..116 Verification API outage (50% capacity drop)
                if 106 <= t < 110:
                    ramp = (t - 105) / 4.0
                    u += 0.58 * ramp
                    e += 0.45 * ramp
                    s -= 0.42 * ramp
                elif 110 <= t <= 128:
                    decay = np.exp(-(t - 110) / 14.0)
                    u += 0.62 * decay
                    e += 0.42 * decay
                    s -= 0.60 * decay
                    pol = 1.35 * decay
                if 110 <= t <= 116:
                    verification_degradation[t] = 0.50

            satisfaction[t] = float(np.clip(s, -1.0, 1.0))
            urgency[t] = float(np.clip(u, 0.0, 1.0))
            expectation[t] = float(np.clip(e, 0.0, 1.0))
            policy_shock[t] = pol

            # Ground-truth arrivals respond to lagged sentiment (lead time 2-4 days) + policy shock
            lag_t = max(0, t - 3)
            base_lam = self.seasonal_baseline(t)
            sent_mult = np.exp(
                self.beta_u * (urgency[lag_t] - 0.22)
                + self.beta_e * (expectation[lag_t] - 0.18)
                - self.beta_s * (satisfaction[lag_t] - 0.35)
            )
            mean_arr = base_lam * sent_mult + self.gamma_pol * policy_shock[t]
            true_arrivals[t] = max(20.0, rng.poisson(max(1.0, mean_arr)))

        return {
            "days": days,
            "true_arrivals": true_arrivals,
            "satisfaction": satisfaction,
            "urgency": urgency,
            "expectation": expectation,
            "policy_shock": policy_shock,
            "verification_degradation": verification_degradation,
            "review_complexity": review_complexity,
        }

    def forecast_static_historical(self, day: int, history: np.ndarray) -> float:
        """Static historical forecast using 28-day trailing moving average."""
        if day < 7:
            return self.seasonal_baseline(day)
        window = history[max(0, day - 28):day]
        return float(np.mean(window))

    def forecast_telemetry_only(self, day: int, history: np.ndarray) -> float:
        """Non-sentiment digital twin forecast using EWMA on observed arrivals."""
        if day == 0:
            return self.seasonal_baseline(0)
        alpha = 0.25
        ewma = history[0]
        for val in history[1:day]:
            ewma = alpha * val + (1.0 - alpha) * ewma
        seasonal_ratio = self.seasonal_baseline(day) / max(1.0, self.seasonal_baseline(day - 1))
        return float(ewma * seasonal_ratio)

    def forecast_sentiment_augmented(
        self,
        day: int,
        history: np.ndarray,
        sentiment_hist: list[SentimentSignal],
        planned_policy_delta: float = 0.0,
    ) -> float:
        """Proposed sentiment-augmented demand forecast leveraging 3-day leading citizen signals."""
        base = self.seasonal_baseline(day)
        if not sentiment_hist:
            return base
        # Use recent 3-day smoothed sentiment signals
        recent = sentiment_hist[-3:]
        u_bar = float(np.mean([x.urgency for x in recent]))
        e_bar = float(np.mean([x.expectation for x in recent]))
        s_bar = float(np.mean([x.satisfaction for x in recent]))

        sent_mult = np.exp(
            self.beta_u * (u_bar - 0.22)
            + self.beta_e * (e_bar - 0.18)
            - self.beta_s * (s_bar - 0.35)
        )
        # Blend with short-term arrival residual correction
        pred = base * sent_mult + self.gamma_pol * planned_policy_delta
        if day >= 3:
            recent_obs = float(np.mean(history[day - 3:day]))
            pred = 0.82 * pred + 0.18 * recent_obs
        return float(max(20.0, pred))
