"""Remove display metadata from model prompts without changing validation rules."""
from functools import lru_cache
import json


@lru_cache(maxsize=8)
def response_schema_text(result_type):
    """Only immutable application schemas are shared, never runtime settings or dialogue."""
    return json.dumps(prompt_schema(result_type.model_json_schema()), ensure_ascii=False, separators=(",", ":"))


def prompt_schema(schema):
    if not isinstance(schema, dict):
        return schema
    mappings = {"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"}
    children = {"items", "additionalProperties", "contains", "not", "if", "then", "else", "propertyNames"}
    arrays = {"allOf", "anyOf", "oneOf", "prefixItems"}
    result = {}
    for key, value in schema.items():
        if key in {"title", "$comment", "examples"}:
            continue
        if key in mappings and isinstance(value, dict):
            result[key] = {name: prompt_schema(child) for name, child in value.items()}
        elif key in children:
            result[key] = prompt_schema(value)
        elif key in arrays and isinstance(value, list):
            result[key] = [prompt_schema(child) for child in value]
        else:
            # enum/const/default contain data, not schemas; preserve literal values.
            result[key] = value
    return result
