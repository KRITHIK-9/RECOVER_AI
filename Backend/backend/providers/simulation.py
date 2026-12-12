from typing import Dict, Any
from backend.providers.base import PaymentProvider
from backend.pipeline.simulator import simulate_recovery_outcome


class SimulationProvider(PaymentProvider):
    """Offline provider: outcomes come from the probabilistic simulator (no money moves)."""

    name = "SIMULATION"

    def __init__(self, seed: int = 42):
        self.seed = seed

    def execute_action(self, action: str, transaction_data: Dict[str, Any], attempt: int = 1) -> Dict[str, Any]:
        txn_copy = dict(transaction_data)
        txn_copy["recommended_action"] = action
        res = simulate_recovery_outcome(txn_copy, seed=self.seed, attempt=attempt)
        return {
            "provider": self.name,
            "transaction_id": transaction_data.get("transaction_id"),
            "action_executed": action,
            "attempt": attempt,
            "status": res["recovery_status"],  # RECOVERED / NOT_RECOVERED
            "recovered_amount": res["recovered_amount"],
            "probability": res["recovery_probability"],
            "outcome_source": "SIMULATED",
            "provider_reference": None,
            "message": res["simulation_note"],
        }

    def check_status(self, transaction_id: str) -> Dict[str, Any]:
        return {"provider": self.name, "transaction_id": transaction_id, "status": "CHECKED"}
