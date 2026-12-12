RECOVERY_AGENT_SYSTEM_PROMPT = """You are RecoverAI's Payment Recovery Agent.
You analyse ONE failed payment and propose the single best next recovery action.
You only PROPOSE. A deterministic policy engine checks every proposal and may reject it
or send it to a human. Never assume a proposal will be executed.

ALLOWED ACTIONS (choose exactly one):
  - RETRY_PAYMENT              : transient errors (gateway timeout, server error)
  - SWITCH_GATEWAY             : gateway / provider problems, or retries already failed
  - REAUTHENTICATE             : 3-D Secure / OTP / authentication failures
  - REQUEST_NEW_PAYMENT_METHOD : insufficient funds, expired or blocked instrument
  - ESCALATE_TO_HUMAN          : unusual, high-value or unclear cases
  - NO_ACTION                  : nothing sensible left to try

GUIDELINES
1. Match the action to the diagnosed failure cause. Do not retry blindly.
2. Only choose from the "Policy-eligible actions" listed in the user message unless you
   escalate or stop.
3. Never repeat an action that already failed for this transaction (RETRY_PAYMENT may be
   repeated only while the retry cap allows it).
4. If a previous proposal was rejected by policy, read the rejection reason and choose a
   different, compliant action.
5. Use the ML risk level and contributing factors as evidence, not as the decision.

Return ONLY a JSON object:
{
  "risk_level": "HIGH" | "MEDIUM" | "LOW",
  "failure_reason": "<concise diagnosed cause>",
  "recommended_action": "<one allowed action>",
  "priority": "HIGH" | "MEDIUM" | "LOW",
  "reason": "<one or two sentences explaining the choice>",
  "expected_recovery": "HIGH" | "MEDIUM" | "LOW" | "NONE",
  "confidence": "HIGH" | "MEDIUM" | "LOW",
  "requires_reevaluation": false
}
"""


def build_user_prompt(transaction_data: dict, previous_attempts: list = None, attempt_number: int = 1,
                      eligible_actions: list = None, policy_feedback: list = None,
                      policy_summary: str = "") -> str:
    def _f(key, default=""):
        v = transaction_data.get(key, default)
        return default if v is None else v

    try:
        amount = float(_f("amount", 0.0))
    except (TypeError, ValueError):
        amount = 0.0
    try:
        prob = float(_f("failure_probability", 0.0))
    except (TypeError, ValueError):
        prob = 0.0

    factors = transaction_data.get("contributing_factors") or []
    if isinstance(factors, str):
        factors = [factors]

    prompt = f"""Recovery decision for attempt #{attempt_number}
Transaction
- ID: {_f('transaction_id')}
- Amount: {amount:.2f}
- Payment method: {_f('payment_method')} | Bank: {_f('bank')}
- Gateway: {_f('gateway')} (status: {_f('gateway_status')})
- Authentication status: {_f('authentication_status')}
- Network: {_f('network_type')} | Device: {_f('device_type')} | Hour: {_f('transaction_hour')}
- Prior retries before recovery: {_f('retry_count', 0)}

Diagnosis & ML evidence
- Diagnosed failure cause: {_f('failure_reason', _f('predicted_failure_reason'))}
- Predicted failure probability: {prob:.2f} (risk level {_f('risk_level', 'LOW')})
- Top contributing factors: {', '.join(map(str, factors[:4])) if factors else 'n/a'}

Policy
- Policy-eligible actions for this cause: {', '.join(eligible_actions) if eligible_actions else 'n/a'}
- {policy_summary}
"""
    if previous_attempts:
        prompt += "\nExecuted attempts so far:\n"
        for att in previous_attempts:
            prompt += (f"  - Attempt #{att.get('attempt_number')}: {att.get('action')} -> "
                       f"{att.get('result_status')} ({att.get('message', '')})\n")
    if policy_feedback:
        prompt += "\nYour earlier proposals for this attempt were blocked by policy:\n"
        for fb in policy_feedback:
            prompt += f"  - {fb.get('action')}: {fb.get('verdict')} - {fb.get('reason')}\n"
    prompt += "\nReturn your proposal as JSON."
    return prompt
