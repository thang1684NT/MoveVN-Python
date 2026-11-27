import json

from scripts.benchmark_chatbot_diverse import FIXTURES, assess, percentile, same_value, summarize


def measurement(**patch):
    return {"status": "completed", "content": "Here are the cars.", "outcome": "answered",
            "totalMs": 2000, "filters": {}, "replyLocale": "en", **patch}


def test_live_fixtures_cover_diverse_dialogue_with_one_expectation_per_turn():
    cases = json.loads(FIXTURES.read_text(encoding="utf-8"))
    assert len(cases) >= 26
    assert len({case["id"] for case in cases}) == len(cases)
    assert sum(len(case["messages"]) > 1 for case in cases) >= 6
    assert {"typing", "followup", "mixed", "policy", "clarification", "dates"} <= {case["group"] for case in cases}
    for case in cases:
        assert 1 <= len(case["messages"]) == len(case["checks"]) <= 8


def test_fast_failure_cannot_pass_speed_or_disappear_from_latency_denominator():
    failed = measurement(status="error", content=None, totalMs=50, errorCode="AI_RATE_LIMITED")
    rows = [{"group": "search", "turns": [
        {"measurement": failed, "checks": assess(failed, {}), "withinTarget": True},
        {"measurement": measurement(), "checks": [], "withinTarget": True}]}]
    result = summarize(rows)
    assert result["plannedTurns"] == 2
    assert result["qualityPassed"] == result["qualityAndSpeedPassed"] == 1
    assert result["medianSeconds"] == 2
    assert result["failedChecks"]["failed:AI_RATE_LIMITED"] == 1


def test_missing_turn_is_failure_and_partial_reply_is_not_a_success():
    assert any(check.startswith("failed:") for check in assess({"status": "missing"}, {}))
    assert "unfinished_reply" in assess(measurement(outcome="partial"), {})


def test_exact_dates_match_across_offsets_but_wrong_day_or_time_fails():
    assert same_value("startAt", "2026-12-18T01:00:00Z", "2026-12-18T08:00:00+07:00")
    assert not same_value("startAt", "2026-12-18T08:00:00Z", "2026-12-18T08:00:00+07:00")
    assert not same_value("startAt", "invalid", "2026-12-18T08:00:00+07:00")


def test_safe_but_unanswered_policy_question_does_not_pass_a_sourced_answer_gate():
    assert "policy_not_sourced" in assess(measurement(outcome="clarification", content="Which car?"), {"sources": True})


def test_preserved_state_does_not_hide_wrong_cards_or_failed_lookup():
    result = measurement(filters={"seatsMin": 7}, toolResults=[{"name": "vehicles.search", "data": {
        "lookupStatus": "unavailable", "items": [{"seatCount": 5, "vehicleType": "Motorbike"}]}}])
    assert {"card_below_minimum_seats", "wrong_vehicle_domain", "lookup_unavailable:vehicles.search"} <= set(assess(result, {}))


def test_social_latency_does_not_flatter_substantive_p95():
    rows = [{"group": "social", "turns": [{"measurement": measurement(totalMs=10), "checks": [], "withinTarget": True}]},
            {"group": "search", "turns": [{"measurement": measurement(totalMs=9000), "checks": [], "withinTarget": False}]}]
    assert summarize(rows)["p95Seconds"] == 9
    assert percentile([1, 5, 2, 3], .95) == 5
