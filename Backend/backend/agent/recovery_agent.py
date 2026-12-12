"""
RecoverAI recovery agent: observe -> reason -> propose -> policy check -> act -> observe -> re-evaluate.

* The Gemini agent (or the deterministic rule fallback) PROPOSES an action.
* backend.policy.policy_engine decides whether the proposal is APPROVED, REJECTED or ESCALATED.
* Only approved actions reach the payment provider through the controlled tool registry.
* Every proposal, verdict, execution and outcome is returned for the audit trail.
"""
import json
import logging
import os
import time
from typing import Dict, Any, List, Optional, Tuple

import pandas as pd

from backend.agent.schemas import AgentRecoveryRecommendation
from backend.agent.prompts import RECOVERY_AGENT_SYSTEM_PROMPT, build_user_prompt
from backend.pipeline.recovery_engine import recommend_recovery_action as fallback_recovery_action
from backend.policy.policy_engine import (
    load_policy, evaluate_action, eligible_actions, APPROVED, ESCALATED, PolicyConfig,
)
from backend.tools.recovery_tools import execute_recovery_tool

logger = logging.getLogger(__name__)

MAX_PROPOSALS_PER_ATTEMPT = 2
CONFIDENCE_SCORE = {"HIGH": 0.95, "MEDIUM": 0.75, "LOW": 0.50}

# --------------------------------------------------------------------------- LLM budget
_LLM_STATE = {"calls": 0, "errors": 0, "consecutive_errors": 0, "limit": None, "disabled": False}


def reset_llm_budget(limit: Optional[int] = None) -> None:
    """Reset per-run counters. LLM_MAX_CALLS_PER_RUN caps Gemini calls (cost/latency control)."""
    _LLM_STATE.update({
        "calls": 0, "errors": 0, "consecutive_errors": 0, "disabled": False,
        "limit": int(limit if limit is not None else os.getenv("LLM_MAX_CALLS_PER_RUN", "300")),
    })


def get_llm_usage() -> Dict[str, Any]:
    return dict(_LLM_STATE)


def llm_configured() -> bool:
    return bool(os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY"))


def get_llm_client():
    api_key = os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    try:
        from google import genai
        try:
            return genai.Client(api_key=api_key, http_options={"timeout": 30000})
        except TypeError:
            return genai.Client(api_key=api_key)
    except Exception as e:  # pragma: no cover - depends on SDK install
        logger.warning(f"Failed to initialise Google GenAI SDK: {e}")
        return None


def consult_gemini_agent(txn_data: Dict[str, Any], previous_attempts: List[Dict[str, Any]] = None,
                         attempt_number: int = 1, eligible: Optional[List[str]] = None,
                         policy_feedback: Optional[List[Dict[str, Any]]] = None,
                         policy: Optional[PolicyConfig] = None) -> Optional[Dict[str, Any]]:
    """Ask Gemini for a proposal. Returns None when the LLM is unavailable, over budget or invalid."""
    if _LLM_STATE["limit"] is None:
        reset_llm_budget()
    if _LLM_STATE["disabled"] or _LLM_STATE["calls"] >= _LLM_STATE["limit"]:
        return None
    client = get_llm_client()
    if not client:
        return None

    policy = policy or load_policy()
    model_name = os.getenv("LLM_MODEL", "gemini-2.5-flash")
    summary = (f"Limits: max {policy.max_attempts_per_transaction} attempts, max "
               f"{policy.max_retry_payment_per_transaction} retries, {policy.recovery_window_hours:g}h window, "
               f"amounts above {policy.auto_recovery_amount_limit:,.0f} need human approval.")
    _LLM_STATE["calls"] += 1
    try:
        prompt = build_user_prompt(txn_data, previous_attempts=previous_attempts, attempt_number=attempt_number,
                                   eligible_actions=eligible, policy_feedback=policy_feedback,
                                   policy_summary=summary)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config={
                "system_instruction": RECOVERY_AGENT_SYSTEM_PROMPT,
                "response_mime_type": "application/json",
                "temperature": 0.2,
            },
        )
        parsed = json.loads(response.text)
        rec = AgentRecoveryRecommendation(**parsed)  # strict schema validation
        _LLM_STATE["consecutive_errors"] = 0
        return {
            "recommended_action": rec.recommended_action.value,
            "priority": rec.priority.value,
            "reason": f"[Gemini Agent] {rec.reason}",
            "expected_recovery": rec.expected_recovery.value,
            "confidence": rec.confidence.value,
            "decision_source": "GEMINI_AGENT",
        }
    except Exception as e:
        _LLM_STATE["errors"] += 1
        _LLM_STATE["consecutive_errors"] += 1
        if _LLM_STATE["consecutive_errors"] >= 3:
            _LLM_STATE["disabled"] = True  # circuit breaker: stop calling a failing API
            logger.warning("Gemini failed 3 times in a row; using rule fallback for the rest of this run.")
        logger.warning(f"Gemini call failed or returned invalid output ({e}). Using rule fallback.")
        return None


# --------------------------------------------------------------------------- state helpers
def is_failed_payment(txn: Dict[str, Any]) -> bool:
    return str(txn.get("payment_status", "")).strip().lower() in ("failed", "fail", "false", "0")


def apply_attempt_to_state(state: Dict[str, Any], action: str, tool_result: Dict[str, Any]) -> None:
    """Dynamic state propagation after a failed attempt (shared with the evaluator)."""
    try:
        state["retry_count"] = int(float(state.get("retry_count", 0) or 0)) + 1
    except (TypeError, ValueError):
        state["retry_count"] = 1
    if action == "SWITCH_GATEWAY":
        state["gateway"] = "Secondary_Backup_Gateway"
        state["gateway_status"] = "REROUTED"
    elif action == "REAUTHENTICATE":
        state["authentication_status"] = "RE_REQUESTED"
    elif action == "REQUEST_NEW_PAYMENT_METHOD":
        state["payment_method"] = "Alternate_Method"
    state["last_failure_note"] = tool_result.get("message", "")


def _propose(dynamic_txn, history, attempt, feedback, policy, use_llm) -> Tuple[Dict[str, Any], str]:
    if use_llm:
        res = consult_gemini_agent(dynamic_txn, previous_attempts=history, attempt_number=attempt,
                                   eligible=eligible_actions(dynamic_txn, policy),
                                   policy_feedback=feedback, policy=policy)
        if res:
            return res, "GEMINI_AGENT"
    res = fallback_recovery_action(dynamic_txn, history, policy)
    res = dict(res)
    res["reason"] = f"[Rule Engine] {res['reason']}"
    res["confidence"] = "MEDIUM"
    return res, "RULE_BASED_FALLBACK"


# --------------------------------------------------------------------------- main workflow
def execute_agent_recovery_workflow(txn_data: Dict[str, Any], max_attempts: int = 2,
                                    policy: Optional[PolicyConfig] = None,
                                    use_llm: bool = True, executor=None) -> Dict[str, Any]:
    """executor(action, txn_id, state, attempt) -> tool result; defaults to the controlled tool registry."""
    t0 = time.perf_counter()
    executor = executor or execute_recovery_tool
    policy = policy or load_policy()
    txn_id = str(txn_data.get("transaction_id", "UNKNOWN"))
    risk_level = str(txn_data.get("risk_level", "LOW")).upper()
    cause = str(txn_data.get("failure_reason") or "")
    if cause in ("", "None", "nan"):
        cause = str(txn_data.get("predicted_failure_reason") or "Unknown")

    base_trace = {
        "transaction_id": txn_id,
        "ml_prediction": str(txn_data.get("predicted_status", "")),
        "failure_probability": float(txn_data.get("failure_probability", 0.0) or 0.0),
        "risk_level": risk_level,
        "failure_reason": cause if is_failed_payment(txn_data) else "None",
    }

    # ---- Observe: successful payments are never "recovered"
    if not is_failed_payment(txn_data):
        rec = fallback_recovery_action(txn_data, [], policy)
        trace = dict(base_trace, **{
            "context_considered": {"payment_status": str(txn_data.get("payment_status", ""))},
            "agent_decision": rec["reason"], "selected_action": "NO_ACTION", "tool_executed": "none",
            "tool_result": {}, "number_of_attempts": 0, "reevaluation_result": "Not applicable.",
            "final_outcome": "NOT_APPLICABLE", "decision_source": "RULE_BASED_FALLBACK", "confidence": "HIGH",
            "policy_decisions": [],
        })
        return {
            "transaction_id": txn_id, "final_outcome": "NOT_APPLICABLE", "recovered_amount": 0.0,
            "recommended_action": "NO_ACTION", "priority": "LOW", "reason": rec["reason"],
            "expected_recovery": "NONE", "decision_source": "RULE_BASED_FALLBACK", "confidence": "HIGH",
            "number_of_attempts": 0, "attempts": [], "policy_decisions": [], "policy_rejections": 0,
            "escalated": False, "escalation": None,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2), "decision_trace": trace,
        }

    max_eff = max(1, min(int(max_attempts), policy.max_attempts_per_transaction))
    dynamic_txn = dict(txn_data)
    history: List[Dict[str, Any]] = []
    decisions: List[Dict[str, Any]] = []
    final_status, recovered_amount = "NOT_RECOVERED", 0.0
    last = {"action": "NO_ACTION", "priority": "LOW", "reason": "", "expected_recovery": "NONE",
            "source": "RULE_BASED_FALLBACK", "confidence": "MEDIUM"}
    escalation = None
    stop_reason = ""

    for attempt in range(1, max_eff + 1):
        feedback: List[Dict[str, Any]] = []
        chosen = None
        stop = False

        # ---- Reason & propose (with policy feedback), up to N proposals
        for p_idx in range(1, MAX_PROPOSALS_PER_ATTEMPT + 1):
            res, source = _propose(dynamic_txn, history, attempt, feedback, policy, use_llm)
            action = res["recommended_action"]
            decision = evaluate_action(action, dynamic_txn, history, policy)
            decisions.append({
                "transaction_id": txn_id, "attempt_number": attempt, "proposal_number": p_idx,
                "proposed_by": source, "action": action, "verdict": decision.verdict,
                "rules_violated": decision.rules_violated, "reason": decision.reason,
            })
            last.update({"action": action, "priority": res.get("priority", "MEDIUM"), "reason": res["reason"],
                         "expected_recovery": res.get("expected_recovery", "MEDIUM"), "source": source,
                         "confidence": res.get("confidence", "MEDIUM")})
            if action == "NO_ACTION":
                stop, stop_reason = True, res["reason"]
                break
            if decision.verdict == APPROVED:
                chosen = (action, res, source)
                break
            if decision.verdict == ESCALATED:
                escalation = {"proposed_action": action, "reason": decision.reason,
                              "rules": decision.rules_violated, "proposed_by": source}
                break
            feedback.append(decision.to_dict())
            if source == "RULE_BASED_FALLBACK":
                break  # the rule engine is already policy-aware; no point asking again

        if escalation:
            final_status = "ESCALATED"
            break

        # ---- Safety net: every LLM proposal rejected -> policy-safe rule choice
        if chosen is None and not stop:
            res = fallback_recovery_action(dynamic_txn, history, policy)
            action = res["recommended_action"]
            decision = evaluate_action(action, dynamic_txn, history, policy)
            decisions.append({
                "transaction_id": txn_id, "attempt_number": attempt, "proposal_number": len(feedback) + 1,
                "proposed_by": "POLICY_SAFE_FALLBACK", "action": action, "verdict": decision.verdict,
                "rules_violated": decision.rules_violated, "reason": decision.reason,
            })
            last.update({"action": action, "priority": res.get("priority", "MEDIUM"),
                         "reason": f"[Policy-safe fallback] {res['reason']}",
                         "expected_recovery": res.get("expected_recovery", "NONE"),
                         "source": "POLICY_SAFE_FALLBACK", "confidence": "MEDIUM"})
            if action == "NO_ACTION":
                stop, stop_reason = True, res["reason"]
            elif decision.verdict == APPROVED:
                chosen = (action, res, "POLICY_SAFE_FALLBACK")
            elif decision.verdict == ESCALATED:
                escalation = {"proposed_action": action, "reason": decision.reason,
                              "rules": decision.rules_violated, "proposed_by": "POLICY_SAFE_FALLBACK"}
                final_status = "ESCALATED"
                break

        if stop or chosen is None:
            break

        # ---- Act through the controlled tool registry
        action, res, source = chosen
        try:
            tool_result = executor(action, txn_id, dynamic_txn, attempt=attempt)
        except Exception as e:  # provider/tool failure is logged, never crashes the batch
            tool_result = {"status": "ERROR", "recovered_amount": 0.0, "message": f"Tool execution error: {e}"}
        status = tool_result.get("status", "NOT_RECOVERED")
        amount = float(tool_result.get("recovered_amount", 0.0) or 0.0)
        history.append({
            "attempt_number": attempt, "action": action, "result_status": status,
            "message": tool_result.get("message", ""), "recovered_amount": amount,
            "provider": tool_result.get("provider", ""), "decision_source": source,
            "provider_reference": tool_result.get("provider_reference"),
        })

        # ---- Observe & re-evaluate
        if status == "RECOVERED":
            final_status, recovered_amount = "RECOVERED", amount
            break
        apply_attempt_to_state(dynamic_txn, action, tool_result)

    executed = len(history)
    rejections = sum(1 for d in decisions if d["verdict"] == "REJECTED")
    exception = any(h["result_status"] == "ERROR" for h in history)
    if final_status == "RECOVERED":
        reeval = f"Recovered on attempt {executed}."
    elif final_status == "ESCALATED":
        reeval = f"Escalated to human review after {executed} attempt(s): {escalation['reason']}"
    elif stop_reason:
        reeval = f"Stopped after {executed} attempt(s): {stop_reason}"
    else:
        reeval = f"Not recovered after {executed} attempt(s)."

    trace = dict(base_trace, **{
        "context_considered": {
            "amount": float(dynamic_txn.get("amount", 0.0) or 0.0),
            "payment_method": str(txn_data.get("payment_method", "")),
            "bank": str(txn_data.get("bank", "")),
            "gateway": str(txn_data.get("gateway", "")),
            "gateway_status": str(txn_data.get("gateway_status", "")),
            "network_type": str(txn_data.get("network_type", "")),
            "retry_count": int(float(txn_data.get("retry_count", 0) or 0)),
            "eligible_actions": eligible_actions(txn_data, policy),
        },
        "agent_decision": last["reason"],
        "selected_action": history[-1]["action"] if history else last["action"],
        "tool_executed": f"tool_{history[-1]['action'].lower()}" if history else "none",
        "tool_result": history[-1] if history else {},
        "number_of_attempts": executed,
        "reevaluation_result": reeval,
        "final_outcome": final_status,
        "decision_source": last["source"],
        "confidence": last["confidence"],
        "policy_decisions": decisions,
    })

    return {
        "transaction_id": txn_id,
        "final_outcome": final_status,
        "recovered_amount": recovered_amount,
        "recommended_action": history[-1]["action"] if history else last["action"],
        "priority": last["priority"],
        "reason": last["reason"],
        "expected_recovery": last["expected_recovery"],
        "decision_source": last["source"],
        "confidence": last["confidence"],
        "number_of_attempts": executed,
        "attempts": history,
        "policy_decisions": decisions,
        "policy_rejections": rejections,
        "escalated": final_status == "ESCALATED",
        "escalation": escalation,
        "exception": exception,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        "decision_trace": trace,
    }


def process_batch_agent_recoveries(df: pd.DataFrame, max_attempts: int = 2, use_llm: bool = True,
                                   policy: Optional[PolicyConfig] = None):
    """
    Run the agent over every row. Returns
    (df_out, attempts_flat, traces_flat, policy_decisions_flat).
    """
    policy = policy or load_policy()
    reset_llm_budget()
    df_out = df.copy()
    cols = {k: [] for k in ["recommended_action", "priority", "agent_reasoning", "expected_recovery",
                            "decision_source", "confidence_score", "recovery_status", "recovered_amount",
                            "number_of_attempts", "policy_rejections", "escalated", "escalation_action",
                            "escalation_reason", "latency_ms"]}
    attempts_flat, traces_flat, policy_flat = [], [], []

    for row in df_out.to_dict(orient="records"):
        wf = execute_agent_recovery_workflow(row, max_attempts=max_attempts, policy=policy, use_llm=use_llm)
        cols["recommended_action"].append(wf["recommended_action"])
        cols["priority"].append(wf["priority"])
        cols["agent_reasoning"].append(wf["reason"])
        cols["expected_recovery"].append(wf["expected_recovery"])
        cols["decision_source"].append(wf["decision_source"])
        cols["confidence_score"].append(CONFIDENCE_SCORE.get(wf["confidence"], 0.75))
        cols["recovery_status"].append(wf["final_outcome"])
        cols["recovered_amount"].append(wf["recovered_amount"])
        cols["number_of_attempts"].append(wf["number_of_attempts"])
        cols["policy_rejections"].append(wf["policy_rejections"])
        cols["escalated"].append(wf["escalated"])
        cols["escalation_action"].append((wf["escalation"] or {}).get("proposed_action"))
        cols["escalation_reason"].append((wf["escalation"] or {}).get("reason"))
        cols["latency_ms"].append(wf["latency_ms"])
        for att in wf["attempts"]:
            att["transaction_id"] = wf["transaction_id"]
            attempts_flat.append(att)
        traces_flat.append(wf["decision_trace"])
        policy_flat.extend(wf["policy_decisions"])

    for k, v in cols.items():
        df_out[k] = v
    return df_out, attempts_flat, traces_flat, policy_flat


def analyze_and_recommend(txn_data: Dict[str, Any]) -> Dict[str, Any]:
    wf = execute_agent_recovery_workflow(txn_data, max_attempts=1)
    return {
        "recommended_action": wf["recommended_action"],
        "priority": wf["priority"],
        "reason": wf["reason"],
        "expected_recovery": wf["expected_recovery"],
        "source": wf["decision_source"],
    }


def process_batch_recovery_decisions(df: pd.DataFrame) -> pd.DataFrame:
    df_out, _, _, _ = process_batch_agent_recoveries(df)
    return df_out
