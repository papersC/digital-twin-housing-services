"""Multi-agent orchestration layer for the housing digital twin.

Coordinates five specialized autonomous agents:
    1. SentimentAnalysisAgent (A_sent)
    2. DemandForecastingAgent (A_dem)
    3. ProcessCapacityAgent   (A_cap)
    4. PolicySimulationAgent  (A_pol)
    5. CrisisResponseAgent    (A_cris)
"""

from dataclasses import dataclass
import numpy as np
from src.digital_twin import HousingDigitalTwin, STAGE_SLA_DAYS, TwinState
from src.sentiment_demand import SentimentDemandModel, SentimentSignal


@dataclass
class AgentDecision:
    capacity_allocation: np.ndarray
    triage_active: bool
    crisis_alert: bool
    predicted_demand: float
    policy_rollout_risk: float
    requires_interagency_approval: bool


class MultiAgentOrchestrator:
    """Closed-loop multi-agent coordinator operating over the housing digital twin."""

    def __init__(
        self,
        base_capacities: np.ndarray,
        demand_model: SentimentDemandModel,
        mode: str = "S-ABDT",
    ) -> None:
        self.base_capacities = base_capacities.copy()
        self.total_capacity_pool = float(np.sum(base_capacities))
        self.demand_model = demand_model
        self.mode = mode  # "Static-HF", "DT-Base", "Agentic-DT", "S-ABDT"
        self.crisis_detected_day: int | None = None
        self.crisis_mitigated_day: int | None = None

    def _sentiment_agent_shift_score(self, sentiment_hist: list[SentimentSignal]) -> float:
        """A_sent: Computes composite citizen distress & expectation shift score."""
        if not sentiment_hist:
            return 0.0
        cur = sentiment_hist[-1]
        # Normalized anomaly score combining urgency, expectation, and negative satisfaction
        score = 0.45 * cur.urgency + 0.35 * cur.expectation + 0.20 * max(0.0, -cur.satisfaction)
        return float(score)

    def _policy_simulation_agent(
        self,
        twin: HousingDigitalTwin,
        forecast_demand: float,
        candidate_caps: np.ndarray,
        horizon: int = 7,
    ) -> float:
        """A_pol: Executes a 7-day counterfactual rollout on a cloned twin state."""
        sim_twin = HousingDigitalTwin(
            base_capacities=self.base_capacities,
            initial_budget_k=twin.state.budget_remaining,
        )
        sim_twin.state = twin.clone_state()
        max_breach = 0.0
        for _ in range(horizon):
            st = sim_twin.step(
                arrivals=forecast_demand,
                sentiment_vec=sim_twin.state.sentiment,
                capacity_allocation=candidate_caps,
                triage_active=False,
            )
            max_breach = max(max_breach, float(np.max(st.sla_breach_rate)))
        return max_breach

    def decide(
        self,
        day: int,
        twin: HousingDigitalTwin,
        arrival_history: np.ndarray,
        sentiment_hist: list[SentimentSignal],
        planned_policy_delta: float = 0.0,
    ) -> AgentDecision:
        """Execute one orchestration cycle across all five agents."""
        state: TwinState = twin.state

        # 1. Demand Forecasting Agent (A_dem)
        if self.mode == "Static-HF":
            pred_demand = self.demand_model.forecast_static_historical(day, arrival_history)
            return AgentDecision(
                capacity_allocation=self.base_capacities.copy(),
                triage_active=False,
                crisis_alert=False,
                predicted_demand=pred_demand,
                policy_rollout_risk=0.0,
                requires_interagency_approval=False,
            )

        if self.mode == "DT-Base":
            pred_demand = self.demand_model.forecast_telemetry_only(day, arrival_history)
            # Reactive threshold rule: only reallocate after queues already breach SLA
            caps = self.base_capacities.copy()
            overloaded = state.wait_days > STAGE_SLA_DAYS
            crisis_alert = bool(np.any(state.wait_days > 1.8 * STAGE_SLA_DAYS))
            if np.any(overloaded):
                # Shift up to 12% capacity from under-utilized stages to overloaded stages
                pressure = np.maximum(0.1, state.queues / np.maximum(self.base_capacities, 1.0))
                weights = 0.65 * (self.base_capacities / self.total_capacity_pool) + 0.35 * (
                    pressure / np.sum(pressure)
                )
                caps = weights * self.total_capacity_pool
            if crisis_alert and self.crisis_detected_day is None and day >= 105:
                self.crisis_detected_day = day
            return AgentDecision(
                capacity_allocation=caps,
                triage_active=crisis_alert,
                crisis_alert=crisis_alert,
                predicted_demand=pred_demand,
                policy_rollout_risk=float(np.max(state.sla_breach_rate)),
                requires_interagency_approval=False,
            )

        # Agentic modes ("Agentic-DT" and proposed "S-ABDT"):
        # 1) Sentiment-Analysis Agent (A_sent)
        sent_score = self._sentiment_agent_shift_score(sentiment_hist)

        # 2) Demand-Forecasting Agent (A_dem)
        pred_demand = self.demand_model.forecast_sentiment_augmented(
            day=day,
            history=arrival_history,
            sentiment_hist=sentiment_hist,
            planned_policy_delta=planned_policy_delta,
        )

        # 3) Process-Capacity & Bottleneck Agent (A_cap)
        # Proactive capacity optimization using predicted demand + current queue backlog
        stage_load = np.zeros(5, dtype=float)
        flow = pred_demand
        for i in range(5):
            stage_load[i] = flow + 0.45 * state.queues[i]
            flow *= twin.pass_rates[i]

        # Surge flex pool (+14% overtime/cross-agency digital surge capacity when sentiment/load spikes)
        surge_factor = 1.0
        if sent_score > 0.38 or pred_demand > 1.20 * self.demand_model.base_daily_arrivals:
            surge_factor = 1.14
        pool = self.total_capacity_pool * surge_factor

        # Convex combination keeping minimum floor at 75% of base capacity per stage
        raw_weights = stage_load / np.sum(stage_load)
        caps = np.maximum(0.75 * self.base_capacities, raw_weights * pool)
        caps = caps * (pool / np.sum(caps))

        # 4) Policy-Simulation Agent (A_pol) counterfactual rollout
        rollout_risk = self._policy_simulation_agent(twin, pred_demand, caps, horizon=7)

        # 5) Crisis-Response Agent (A_cris)
        # Early-warning trigger combines sentiment shift + rollout risk + queue velocity
        crisis_alert = bool(
            (sent_score >= 0.44)
            or (rollout_risk >= 0.35)
            or (np.any(state.wait_days > 1.25 * STAGE_SLA_DAYS))
        )
        triage_active = crisis_alert
        if crisis_alert and self.crisis_detected_day is None and day >= 105:
            self.crisis_detected_day = day

        requires_approval = bool(crisis_alert or surge_factor > 1.0 or planned_policy_delta > 0.0)

        return AgentDecision(
            capacity_allocation=caps,
            triage_active=triage_active,
            crisis_alert=crisis_alert,
            predicted_demand=pred_demand,
            policy_rollout_risk=rollout_risk,
            requires_interagency_approval=requires_approval,
        )
