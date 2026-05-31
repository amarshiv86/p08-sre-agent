import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.tools import (
    calculate_error_budget,
    check_slo_status,
    get_runbook,
    query_recent_alerts,
)
from src.agent import parse_tool_call, AgentState


class TestSLOTool:
    def test_known_service_returns_data(self):
        result = check_slo_status("auth-service")
        assert result.success is True
        assert result.data["service"] == "auth-service"
        assert "burn_rate_1h" in result.data
        assert "budget_remaining_pct" in result.data
        assert result.data["status"] in ("OK", "ELEVATED", "WARNING", "CRITICAL")

    def test_unknown_service_returns_error(self):
        result = check_slo_status("nonexistent-service")
        assert result.success is False
        assert "not found" in result.error

    def test_critical_service_detected(self):
        # auth-service has high error rate in mock data
        result = check_slo_status("auth-service")
        assert result.success is True
        assert result.data["burn_rate_1h"] > 1.0

    def test_healthy_service_ok(self):
        result = check_slo_status("payment-service")
        assert result.success is True
        assert result.data["status"] in ("OK", "ELEVATED")


class TestRunbookTool:
    def test_exact_match(self):
        result = get_runbook("higherrorrate")
        assert result.success is True
        assert "immediate_steps" in result.data
        assert len(result.data["immediate_steps"]) > 0

    def test_fuzzy_match(self):
        result = get_runbook("crashloop")
        assert result.success is True
        assert "crashloopbackoff" in result.data["alert"]

    def test_missing_runbook(self):
        result = get_runbook("nonexistentalert12345")
        assert result.success is False
        assert "No runbook found" in result.error

    def test_runbook_has_required_fields(self):
        result = get_runbook("higherrorrate")
        assert result.success is True
        for field in ["alert", "severity", "summary", "immediate_steps", "diagnostic_commands"]:
            assert field in result.data, f"Missing field: {field}"


class TestAlertsTool:
    def test_all_alerts(self):
        result = query_recent_alerts("all")
        assert result.success is True
        assert result.data["total_firing"] > 0
        assert len(result.data["alerts"]) > 0

    def test_critical_filter(self):
        result = query_recent_alerts("critical")
        assert result.success is True
        for alert in result.data["alerts"]:
            assert alert["severity"] == "critical"

    def test_alert_has_required_fields(self):
        result = query_recent_alerts("all")
        for alert in result.data["alerts"]:
            for field in ["id", "service", "alert", "severity", "status", "summary"]:
                assert field in alert, f"Missing field: {field}"


class TestErrorBudgetTool:
    def test_99_9_slo(self):
        result = calculate_error_budget(99.9, 30)
        assert result.success is True
        assert abs(result.data["allowed_downtime_minutes"] - 43.2) < 0.5

    def test_99_5_slo(self):
        result = calculate_error_budget(99.5, 30)
        assert result.success is True
        assert result.data["allowed_downtime_minutes"] > 43.2

    def test_invalid_slo(self):
        result = calculate_error_budget(101.0)
        assert result.success is False

    def test_consumed_budget(self):
        result = calculate_error_budget(99.9, 30, consumed_pct=50.0)
        assert result.success is True
        assert result.data["remaining_minutes"] < result.data["allowed_downtime_minutes"]


class TestAgentParsing:
    def test_parse_tool_call(self):
        text = 'TOOL: check_slo_status\nARGS: {"service_name": "auth-service"}'
        parsed = parse_tool_call(text)
        assert parsed is not None
        assert parsed["type"] == "tool_call"
        assert parsed["tool"] == "check_slo_status"
        assert parsed["args"]["service_name"] == "auth-service"

    def test_parse_answer(self):
        text = "ANSWER: The auth-service is currently in CRITICAL state."
        parsed = parse_tool_call(text)
        assert parsed is not None
        assert parsed["type"] == "answer"
        assert "CRITICAL" in parsed["content"]

    def test_parse_no_match_returns_none(self):
        text = "I need to think about this more."
        parsed = parse_tool_call(text)
        assert parsed is None

    def test_agent_state_trace(self):
        state = AgentState("test query")
        state.add_step("thought", "I should check SLO status")
        trace = state.to_trace()
        assert "Thought" in trace
        assert "I should check SLO status" in trace
