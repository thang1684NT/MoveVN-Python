import json

from jsonschema import Draft202012Validator

from app.schemas.rental_nlu import UnderstandingProposal
from app.services.assistant_prompt_schema import prompt_schema


def test_prompt_compaction_keeps_named_fields_literal_data_and_validation_rules():
    schema = {"title": "Response", "type": "object", "additionalProperties": False,
              "properties": {"title": {"title": "Title field", "type": "string", "minLength": 2},
                             "value": {"anyOf": [{"type": "integer", "minimum": 1}, {"type": "null"}]}},
              "required": ["title", "value"], "examples": [{"title": "example", "value": 1}],
              "$defs": {"title": {"title": "Definition", "const": {"title": "literal"}}}}
    original = json.dumps(schema)
    reduced = prompt_schema(schema)
    assert "title" in reduced["properties"]
    assert reduced["$defs"]["title"]["const"] == {"title": "literal"}
    assert "title" not in reduced["properties"]["title"]
    assert json.dumps(schema) == original
    for payload in [{"title": "ok", "value": 1}, {"title": "ok", "value": None},
                    {"title": "x", "value": 1}, {"title": "ok", "value": 0},
                    {"title": "ok", "value": 1, "extra": True}, {"value": 1}]:
        assert Draft202012Validator(schema).is_valid(payload) == Draft202012Validator(reduced).is_valid(payload)


def test_sparse_nlu_prompt_schema_retains_every_slot_constraint_with_fewer_bytes():
    original = UnderstandingProposal.model_json_schema()
    reduced = prompt_schema(original)
    Draft202012Validator.check_schema(reduced)
    assert len(json.dumps(reduced)) < len(json.dumps(original)) * 0.9
    before = original["properties"]["context_updates"]["properties"]
    after = reduced["properties"]["context_updates"]["properties"]
    assert after.keys() == before.keys()
    assert after["seat_count"]["anyOf"] == before["seat_count"]["anyOf"]
    assert reduced["required"] == original["required"]
