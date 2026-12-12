from typing import Optional, List, Dict, Any
from enum import Enum
from pydantic import BaseModel, Field

class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"

class AllowedAction(str, Enum):
    RETRY_PAYMENT = "RETRY_PAYMENT"
    SWITCH_GATEWAY = "SWITCH_GATEWAY"
    REAUTHENTICATE = "REAUTHENTICATE"
    REQUEST_NEW_PAYMENT_METHOD = "REQUEST_NEW_PAYMENT_METHOD"
    NO_ACTION = "NO_ACTION"
    ESCALATE_TO_HUMAN = "ESCALATE_TO_HUMAN"

class PriorityLevel(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"

class ExpectedRecovery(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    NONE = "NONE"

class DecisionConfidence(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"

class AttemptInfo(BaseModel):
    attempt_number: int
    action: str
    result_status: str
    message: str
    recovered_amount: float

class AgentRecoveryRecommendation(BaseModel):
    risk_level: RiskLevel
    failure_reason: str
    recommended_action: AllowedAction
    priority: PriorityLevel
    reason: str = Field(description="Detailed technical reasoning for the selected action.")
    expected_recovery: ExpectedRecovery
    confidence: DecisionConfidence = DecisionConfidence.HIGH
    requires_reevaluation: bool = Field(default=False, description="Set True if further re-evaluation is needed after tool execution.")
