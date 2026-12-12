import datetime
from sqlalchemy import Column, String, Integer, Float, Boolean, DateTime, Text, ForeignKey, JSON
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()

class DatasetMeta(Base):
    __tablename__ = "datasets"
    
    id = Column(String(50), primary_key=True)
    filename = Column(String(255), nullable=False)
    upload_time = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None))
    row_count = Column(Integer, nullable=False)
    col_count = Column(Integer, nullable=False)
    profile_json = Column(JSON, nullable=True)
    status = Column(String(50), default="PROCESSED")
    
    transactions = relationship("TransactionRecord", back_populates="dataset", cascade="all, delete-orphan")

class ModelMeta(Base):
    __tablename__ = "models"
    
    id = Column(String(50), primary_key=True)
    model_name = Column(String(100), nullable=False)
    training_time = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None))
    accuracy = Column(Float, nullable=False)
    precision = Column(Float, nullable=False)
    recall = Column(Float, nullable=False)
    f1_score = Column(Float, nullable=False)
    roc_auc = Column(Float, nullable=True)
    confusion_matrix = Column(JSON, nullable=True)
    model_path = Column(String(500), nullable=False)
    pipeline_path = Column(String(500), nullable=False)
    is_selected = Column(Boolean, default=False)
    metrics_json = Column(JSON, nullable=True)

class TransactionRecord(Base):
    __tablename__ = "transactions"
    
    transaction_id = Column(String(100), primary_key=True)
    dataset_id = Column(String(50), ForeignKey("datasets.id"), nullable=False)
    
    amount = Column(Float, nullable=False)
    payment_method = Column(String(100), nullable=True)
    bank = Column(String(100), nullable=True)
    transaction_hour = Column(Integer, nullable=True)
    device_type = Column(String(100), nullable=True)
    network_type = Column(String(100), nullable=True)
    authentication_status = Column(String(100), nullable=True)
    gateway = Column(String(100), nullable=True)
    gateway_status = Column(String(100), nullable=True)
    retry_count = Column(Integer, default=0)
    actual_failure_reason = Column(String(100), nullable=True)
    actual_payment_status = Column(String(50), nullable=False)
    
    # ML Prediction & Explainability fields
    failure_probability = Column(Float, nullable=True)
    risk_level = Column(String(20), nullable=True)
    predicted_status = Column(String(50), nullable=True)
    predicted_failure_reason = Column(String(100), nullable=True)
    contributing_factors = Column(JSON, nullable=True)
    confidence_score = Column(Float, nullable=True)
    decision_source = Column(String(50), default="RULE_BASED_FALLBACK")
    
    dataset = relationship("DatasetMeta", back_populates="transactions")
    recovery = relationship("RecoveryRecord", uselist=False, back_populates="transaction", cascade="all, delete-orphan")
    attempts = relationship("AttemptRecord", back_populates="transaction", cascade="all, delete-orphan")
    decision_trace = relationship("DecisionTraceRecord", uselist=False, back_populates="transaction", cascade="all, delete-orphan")

class RecoveryRecord(Base):
    __tablename__ = "recoveries"
    
    id = Column(String(50), primary_key=True)
    transaction_id = Column(String(100), ForeignKey("transactions.transaction_id"), nullable=False)
    dataset_id = Column(String(50), nullable=False)
    
    recommended_action = Column(String(100), nullable=False)
    priority = Column(String(20), nullable=True)
    agent_reasoning = Column(Text, nullable=True)
    expected_recovery = Column(String(20), nullable=True)
    decision_source = Column(String(50), default="RULE_BASED_FALLBACK")
    
    recovery_status = Column(String(50), nullable=False) # RECOVERED / NOT_RECOVERED / ESCALATED / NOT_APPLICABLE
    recovered_amount = Column(Float, default=0.0)
    number_of_attempts = Column(Integer, default=0)
    policy_rejections = Column(Integer, default=0)
    escalated = Column(Boolean, default=False)
    latency_ms = Column(Float, nullable=True)
    simulation_timestamp = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None))
    
    transaction = relationship("TransactionRecord", back_populates="recovery")

class AttemptRecord(Base):
    __tablename__ = "attempts"
    
    id = Column(String(100), primary_key=True)
    transaction_id = Column(String(100), ForeignKey("transactions.transaction_id"), nullable=False)
    dataset_id = Column(String(50), nullable=False)
    
    attempt_number = Column(Integer, nullable=False)
    action = Column(String(100), nullable=False)
    result_status = Column(String(50), nullable=False) # RECOVERED / NOT_RECOVERED
    result_message = Column(Text, nullable=True)
    recovered_amount = Column(Float, default=0.0)
    provider = Column(String(100), nullable=True)
    decision_source = Column(String(50), nullable=True)
    provider_reference = Column(JSON, nullable=True)
    timestamp = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None))
    
    transaction = relationship("TransactionRecord", back_populates="attempts")

class DecisionTraceRecord(Base):
    __tablename__ = "decision_traces"
    
    id = Column(String(100), primary_key=True)
    transaction_id = Column(String(100), ForeignKey("transactions.transaction_id"), nullable=False)
    dataset_id = Column(String(50), nullable=False)
    
    ml_prediction = Column(String(50), nullable=True)
    failure_probability = Column(Float, nullable=True)
    risk_level = Column(String(20), nullable=True)
    failure_reason = Column(String(100), nullable=True)
    context_considered = Column(JSON, nullable=True)
    agent_decision = Column(Text, nullable=True)
    selected_action = Column(String(100), nullable=False)
    tool_executed = Column(String(100), nullable=False)
    tool_result = Column(JSON, nullable=True)
    number_of_attempts = Column(Integer, default=1)
    reevaluation_result = Column(Text, nullable=True)
    final_outcome = Column(String(50), nullable=False)
    decision_source = Column(String(50), nullable=False)
    confidence = Column(String(20), nullable=True)
    timestamp = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None))
    
    transaction = relationship("TransactionRecord", back_populates="decision_trace")


class PolicyDecisionRecord(Base):
    """Every proposal checked by the deterministic policy engine (approved, rejected or escalated)."""
    __tablename__ = "policy_decisions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    transaction_id = Column(String(100), index=True, nullable=False)
    dataset_id = Column(String(50), index=True, nullable=False)
    attempt_number = Column(Integer, nullable=False)
    proposal_number = Column(Integer, nullable=False)
    proposed_by = Column(String(50), nullable=False)      # GEMINI_AGENT / RULE_BASED_FALLBACK / POLICY_SAFE_FALLBACK / HUMAN_REVIEWER
    action = Column(String(100), nullable=False)
    verdict = Column(String(20), nullable=False)          # APPROVED / REJECTED / ESCALATED
    rules_violated = Column(JSON, nullable=True)
    reason = Column(Text, nullable=True)
    timestamp = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None))


class EscalationRecord(Base):
    """Human-in-the-loop review queue."""
    __tablename__ = "escalations"

    id = Column(String(120), primary_key=True)
    transaction_id = Column(String(100), index=True, nullable=False)
    dataset_id = Column(String(50), index=True, nullable=False)
    amount = Column(Float, nullable=True)
    failure_reason = Column(String(100), nullable=True)
    proposed_action = Column(String(100), nullable=True)
    reason = Column(Text, nullable=True)
    status = Column(String(30), default="PENDING")        # PENDING / APPROVED / REJECTED
    reviewer_note = Column(Text, nullable=True)
    resolution_outcome = Column(String(50), nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None))
    resolved_at = Column(DateTime, nullable=True)


class PipelineRunRecord(Base):
    """Stores the summary returned by /api/analyze so the dashboard can reload it."""
    __tablename__ = "pipeline_runs"

    id = Column(String(50), primary_key=True)
    dataset_id = Column(String(50), index=True, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None))
    summary_json = Column(JSON, nullable=False)


class EvaluationRunRecord(Base):
    """Results of a rule-based vs ML-only vs agentic comparison."""
    __tablename__ = "evaluation_runs"

    id = Column(String(50), primary_key=True)
    dataset_id = Column(String(50), index=True, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None))
    result_json = Column(JSON, nullable=False)
