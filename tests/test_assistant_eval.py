import json
from pathlib import Path

from scripts.assistant_eval import build_cases, validate_dataset, score_reply


def test_synthetic_dataset_has_diverse_complete_multi_turn_cases():
    cases = build_cases()
    coverage = validate_dataset(cases)
    assert coverage["dialogues"] >= 200
    assert coverage["long_dialogues"] >= 50
    assert len({case["category"] for case in cases}) >= 10
    assert len({tuple(turn["user"] for turn in case["turns"]) for case in cases}) == len(cases)
    for case in cases[:50]:
        greetings = [index for index, turn in enumerate(case["turns"]) if turn["expected"]["intent"] == "GREETING"]
        assert greetings[0] == 0 and greetings[-1] >= 19
        assert any(turn["expected"].get("expected_error") for turn in case["turns"])


def test_checked_in_dataset_is_valid_synthetic_and_matches_generator():
    path = Path(__file__).parent / "fixtures" / "assistant_v3_dialogues.jsonl"
    stored = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    assert stored == build_cases()
    validate_dataset(stored)


def test_eval_judges_repeated_greeting_refusal_and_fabricated_citation_as_failures():
    expected = {"intent": "GREETING", "tool_names": [], "requires_citations": False}
    scores = score_reply(expected, {"intent": "OUT_OF_SCOPE", "tools": []},
        {"content": "Câu này ngoài phạm vi hỗ trợ.", "sources": [{"id": 99, "version": 1}]}, allowed_sources=[])
    assert scores["intent_correct"] is False
    assert scores["greeting_not_refused"] is False
    assert scores["citations_valid"] is False


def test_eval_does_not_count_empty_answer_or_wrong_retained_filters_as_success():
    expected = {"intent": "RENTAL", "tool_names": ["vehicles.search"], "filters": {"seatCount": "7", "province": "Đà Nẵng"}}
    scores = score_reply(expected, {"intent": "RENTAL", "tools": [{"name": "vehicles.search", "arguments": {"seatCount": "7"}}]},
        {"content": "", "sources": []}, allowed_sources=[])
    assert scores["filters_preserved"] is False
    assert scores["nonblank_answer"] is False
