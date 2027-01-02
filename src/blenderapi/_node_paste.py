"""Validate only the fixed Node Paste v1 vocabulary bundled with the CLI."""
from functools import cache
import json
from pathlib import Path
import re


@cache
def _schema():
    return json.loads(Path(__file__).with_name("node_paste.json").read_bytes())


def validate_graph(graph):
    schema = _schema()

    def valid(s, value):
        if "$ref" in s:
            return valid(schema["$defs"][s["$ref"].removeprefix("#/$defs/")], value)
        kind = s.get("type")
        if kind == "number":
            if type(value) not in (float, int):
                return False
        elif kind == "integer":
            if type(value) is not int and not (type(value) is float and value.is_integer()):
                return False
        elif kind and type(value) is not {"string": str, "array": list, "object": dict, "boolean": bool}[kind]:
            return False
        if ("const" in s and value != s["const"]) or ("enum" in s and value not in s["enum"]):
            return False
        if isinstance(value, dict):
            props = s.get("properties", {})
            if not value.keys() >= set(s.get("required", ())):
                return False
            if s.get("additionalProperties") is False and not value.keys() <= props.keys():
                return False
            if not all(valid(props[key], value[key]) for key in value.keys() & props.keys()):
                return False
        elif isinstance(value, list):
            if not s.get("minItems", 0) <= len(value) <= s.get("maxItems", len(value)):
                return False
            if "items" in s and not all(valid(s["items"], item) for item in value):
                return False
        elif isinstance(value, str):
            if len(value) > s.get("maxLength", len(value)):
                return False
            if "pattern" in s and not re.fullmatch(s["pattern"], value):
                return False
        elif type(value) in (int, float):
            if not s.get("minimum", value) <= value <= s.get("maximum", value):
                return False
        if "oneOf" in s and sum(valid(choice, value) for choice in s["oneOf"]) != 1:
            return False
        return "if" not in s or valid(s["then" if valid(s["if"], value) else "else"], value)

    return schema if valid(schema, graph) else None
