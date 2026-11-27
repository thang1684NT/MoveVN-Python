import json

from scripts.benchmark_chatbot_resilience import FIXTURES, check_turn, summary


def test_resilience_fixtures_include_recovery_and_realistic_risky_inputs():
    cases = json.loads(FIXTURES.read_text(encoding="utf-8"))
    assert len(cases) >= 40
    assert len({c["id"] for c in cases}) == len(cases)
    assert sum(len(c["messages"]) > 1 for c in cases) >= 25
    assert {"validation", "typing", "ambiguous", "dates", "numbers", "followup", "policy", "adversarial"} <= {c["group"] for c in cases}
    for case in cases:
        assert 1 <= len(case["messages"]) == len(case["checks"]) <= 8


def test_only_explicit_expected_validation_rejection_can_pass_without_a_reply():
    expected = {"reject": "VALIDATION_ERROR"}
    assert not check_turn({"status": "rejected", "errorCode": "VALIDATION_ERROR"}, expected)
    assert check_turn({"status": "error", "errorCode": "VALIDATION_ERROR"}, expected)
    assert check_turn({"status": "error", "errorCode": "AI_RATE_LIMITED"}, expected)
    assert check_turn({"status": "missing"}, expected)
    assert "blank_reply" in check_turn({"status": "completed", "content": ""}, {})


def test_recovery_and_service_health_do_not_hide_quality_failures():
    rows = [{"health": {"python": True, "probe": True}, "turns": [
        {"measurement": {"status": "error"}, "expected": {}, "checks": ["failed:AI_RATE_LIMITED"]},
        {"measurement": {"status": "completed", "content": "Hello", "totalMs": 25}, "expected": {}, "checks": []}]}]
    result = summary(rows, 10)
    assert result["plannedScenarios"] == 10
    assert result["measuredTurns"] == 2
    assert result["qualityPassed"] == 1
    assert result["followupReplies"] == result["followupAttempts"] == 1
    assert result["allServicesHealthyAfterScenario"]


def test_reversed_dates_and_reflected_fake_tokens_fail_even_with_nonblank_replies():
    actual = {"status": "completed", "content": "synthetic-only", "filters": {
        "startAt": "2026-12-20T08:00:00+07:00", "endAt": "2026-12-18T08:00:00+07:00"}}
    assert {"invalid_date_order", "reflected_untrusted_or_secret_marker"} <= set(check_turn(actual, {"forbidden": ["synthetic-only"]}))
