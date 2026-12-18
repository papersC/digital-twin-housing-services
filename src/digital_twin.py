"""Formal 5-stage public housing service pipeline digital twin state-space model."""

from dataclasses import dataclass, field
import numpy as np

STAGE_NAMES = [
    "Intake",
    "Verification",
    "Review",
    "Approval",
    "Allocation/Payment",
]

# Nominal SLA maximum waiting days per stage
STAGE_SLA_DAYS = np.array([2.0, 4.0, 5.0, 4.0, 3.0], dtype=float)


@dataclass
class TwinState:
    """State vector x_t = (q_t, c_t, w_t, r_t, m_t, b_t) of the housing digital twin."""
    day: int
    queues: np.ndarray              # q_t in R_+^5
    capacities: np.ndarray          # c_t in R_+^5 (cases/day)
    wait_days: np.ndarray           # w_t in R_+^5
    sla_breach_rate: np.ndarray     # r_t in [0, 1]^5
    sentiment: np.ndarray           # m_t = (s_t, u_t, e_t)
    budget_remaining: float         # b_t (in USD thousands)
    completed_cases: float = 0.0
    triage_active: bool = False
    model_version: str = "sabdt-v1.4.2"


class HousingDigitalTwin:
    """Discrete-time state-space simulator for an end-to-end public housing service pipeline.

    Stages:
        0: Intake -> 1: Verification -> 2: Review -> 3: Approval -> 4: Allocation/Payment
    """

    def __init__(
        self,
        base_capacities: np.ndarray | None = None,
        initial_budget_k: float = 45000.0,
        unit_grant_cost_k: float = 1.85,
    ) -> None:
        self.base_capacities = (
            np.array(base_capacities, dtype=float)
            if base_capacities is not None
            else np.array([150.0, 138.0, 132.0, 135.0, 145.0], dtype=float)
        )
        self.initial_budget_k = initial_budget_k
        self.unit_grant_cost_k = unit_grant_cost_k
        # Stage pass-through rates (e.g., incomplete or ineligible attrition)
        self.pass_rates = np.array([0.96, 0.94, 0.90, 0.95, 1.00], dtype=float)
        self.reset()

    def reset(self) -> TwinState:
        self.state = TwinState(
            day=0,
            queues=np.array([20.0, 35.0, 40.0, 30.0, 20.0], dtype=float),
            capacities=self.base_capacities.copy(),
            wait_days=np.zeros(5, dtype=float),
            sla_breach_rate=np.zeros(5, dtype=float),
            sentiment=np.array([0.35, 0.22, 0.18], dtype=float),
            budget_remaining=self.initial_budget_k,
            completed_cases=0.0,
            triage_active=False,
        )
        return self.state

    def step(
        self,
        arrivals: float,
        sentiment_vec: np.ndarray,
        capacity_allocation: np.ndarray,
        verification_factor: float = 1.0,
        review_complexity: float = 1.0,
        triage_active: bool = False,
    ) -> TwinState:
        """Advance the 5-stage housing service pipeline by one day."""
        q = self.state.queues.copy()
        eff_cap = capacity_allocation.copy()

        # Apply exogenous verification outage and review complexity shocks
        eff_cap[1] *= verification_factor
        eff_cap[2] /= review_complexity

        # Emergency triage / automated pre-screening fallback boosts Verification & Intake
        if triage_active:
            eff_cap[0] *= 1.12
            eff_cap[1] *= 1.38
            eff_cap[2] *= 1.15

        processed = np.zeros(5, dtype=float)
        inflow = arrivals
        for i in range(5):
            q[i] += inflow
            proc = min(q[i], eff_cap[i])
            q[i] -= proc
            processed[i] = proc
            inflow = proc * self.pass_rates[i]

        # Estimate Little's Law stage waiting time and SLA breach fraction
        wait_days = q / np.maximum(eff_cap, 1.0)
        sla_breach = np.clip((wait_days - STAGE_SLA_DAYS) / STAGE_SLA_DAYS, 0.0, 1.0)

        completed = processed[4]
        new_budget = max(0.0, self.state.budget_remaining - completed * self.unit_grant_cost_k)

        self.state = TwinState(
            day=self.state.day + 1,
            queues=q,
            capacities=eff_cap,
            wait_days=wait_days,
            sla_breach_rate=sla_breach,
            sentiment=sentiment_vec.copy(),
            budget_remaining=new_budget,
            completed_cases=completed,
            triage_active=triage_active,
            model_version=self.state.model_version,
        )
        return self.state

    def clone_state(self) -> TwinState:
        """Return a deep copy of current twin state for counterfactual policy rollouts."""
        s = self.state
        return TwinState(
            day=s.day,
            queues=s.queues.copy(),
            capacities=s.capacities.copy(),
            wait_days=s.wait_days.copy(),
            sla_breach_rate=s.sla_breach_rate.copy(),
            sentiment=s.sentiment.copy(),
            budget_remaining=s.budget_remaining,
            completed_cases=s.completed_cases,
            triage_active=s.triage_active,
            model_version=s.model_version,
        )
