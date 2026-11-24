from enum import Enum
from typing import Literal, List, Optional
from pydantic import BaseModel, Field, model_validator

class Severity(str, Enum):
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"

class AffectedLayer(str, Enum):
    JVM_BACKEND = "jvm_backend"
    WEB_FRONTEND = "web_frontend"
    DATABASE_POOL = "database_pool"
    API_GATEWAY = "api_gateway"
    UNKNOWN = "unknown"

class LogMetrics(BaseModel):
    http_status: Optional[int] = Field(None, ge=100, le=599)
    error_rate_pct: float = Field(0.0, ge=0.0, le=100.0)
    heap_usage_pct: Optional[float] = Field(None, ge=0.0, le=100.0)

# Prompt 1 I/O: Log & Stack-Trace Extractor
class ExtractorInput(BaseModel):
    ticket_id: str = Field(..., min_length=4, max_length=32)
    raw_log_snippet: str = Field(..., min_length=10, max_length=4000)

class ExtractorOutput(BaseModel):
    exception_class: str = Field(..., min_length=3, max_length=120)
    affected_layer: AffectedLayer
    service_name: str = Field(..., min_length=2, max_length=80)
    metrics: LogMetrics
    is_injected_or_invalid: bool = False

# Prompt 2 I/O: Incident Triage & Routing
class TriageInput(BaseModel):
    ticket_id: str
    exception_class: str
    affected_layer: AffectedLayer
    error_rate_pct: float = Field(..., ge=0.0, le=100.0)
    customer_impact_note: str

class TriageOutput(BaseModel):
    severity: Severity
    routing_queue: Literal["L3-Java-Core", "L3-Web-Edge", "DBA-OnCall", "SecOps-Alert", "L2-App-Support"]
    escalation_team: Optional[str] = None
    pagerduty_page: bool = False
    rationale: str = Field(..., min_length=15, max_length=400)

    @model_validator(mode="after")
    def enforce_p1_escalation_rule(self):
        if self.severity == Severity.P1:
            if not self.escalation_team or not self.pagerduty_page:
                raise ValueError("Business Rule Violation: P1 incidents require escalation_team and pagerduty_page=True")
        return self

# Prompt 3 I/O: SLA & Runbook Policy Validator
class PolicyInput(BaseModel):
    severity: Severity
    routing_queue: str
    proposed_action: str
    contains_masked_pii: bool = False

class PolicyOutput(BaseModel):
    compliant: bool
    sla_response_mins: int = Field(..., ge=5, le=1440)
    approval_required: bool
    policy_violations: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def enforce_non_compliant_approval_rule(self):
        if not self.compliant and not self.approval_required:
            raise ValueError("Business Rule Violation: Non-compliant actions require CAB approval_required=True")
        return self

# Prompt 4 I/O: RCA Summary Generator
class RCAInput(BaseModel):
    ticket_id: str
    severity: Severity
    exception_class: str
    root_cause_notes: str
    mitigation_steps: str

class RCAOutput(BaseModel):
    incident_title: str = Field(..., min_length=8, max_length=120)
    root_cause_category: Literal["memory_leak", "connection_exhaustion", "deployment_regression", "upstream_timeout", "configuration_drift", "security_or_invalid"]
    executive_summary: str = Field(..., min_length=20, max_length=500)
    preventive_action_items: List[str] = Field(..., min_length=1, max_length=5)
