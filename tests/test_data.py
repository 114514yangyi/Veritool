"""Tests for the data pipeline.

Fixtures are shape-faithful miniatures of the real corpora: ToolACE's pythonic call syntax
inside a prose system prompt, and When2Call's tools-as-strings with a textual answer.
"""

from __future__ import annotations

import json

from veritool.data.augment import add_distractors, drop_argument, rename_parameters
from veritool.data.build import to_sharegpt
from veritool.data.dedup import dedup, fingerprint
from veritool.data.records import (
    extract_json_array,
    from_toolace,
    from_when2call,
    parse_pythonic_calls,
)
from veritool.data.split import holdout_names, leakage_report, split

TOOLS = [
    {
        "name": "get_weather",
        "description": "Get the weather.",
        "parameters": {"type": "dict", "properties": {"city": {"type": "str"}}, "required": ["city"]},
    }
]

TOOLACE_ROW = {
    "system": "You are an expert.\nHere is a list of functions in JSON format that you can invoke:\n"
    + json.dumps(TOOLS),
    "conversations": [
        {"from": "user", "value": "What is the weather in Paris?"},
        {"from": "assistant", "value": '[get_weather(city="Paris")]'},
    ],
}

WHEN2CALL_ROW = {
    "tools": [json.dumps(TOOLS[0])],
    "messages": [
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", "content": "Apologies, but I cannot access live weather data."},
    ],
}


def test_pythonic_call_parser_handles_multiple_calls_and_nested_values():
    calls = parse_pythonic_calls('[a(x=1, y={"k": 2}), b(z="q, r")]')
    assert calls == [
        {"name": "a", "arguments": {"x": 1, "y": {"k": 2}}},
        {"name": "b", "arguments": {"z": "q, r"}},
    ]


def test_tool_array_is_extracted_from_prose():
    found = extract_json_array(TOOLACE_ROW["system"], "JSON format")
    assert found and found[0]["name"] == "get_weather"


def test_toolace_row_becomes_a_call_record():
    record = from_toolace(TOOLACE_ROW, 0)
    assert record is not None and record.target == "call"
    assert record.calls[0]["name"] == "get_weather"
    assert record.tools[0]["parameters"]["type"] == "object", "relaxed types must be normalised"


def test_when2call_abstention_record():
    record = from_when2call(WHEN2CALL_ROW, 0)
    assert record is not None
    assert record.target == "abstain"
    assert record.calls == []


def test_dedup_is_case_and_punctuation_insensitive():
    a = from_toolace(TOOLACE_ROW, 0)
    noisy = json.loads(json.dumps(TOOLACE_ROW))
    noisy["conversations"][0]["value"] = "what is the weather in paris"
    noisy["conversations"][1]["value"] = '  [get_weather(city="Paris")]  '
    b = from_toolace(noisy, 1)
    assert fingerprint(a) == fingerprint(b)
    kept, dropped = dedup([a, b])
    assert len(kept) == 1 and dropped == 1


def test_split_holds_out_tool_names_and_leaks_nothing():
    rows = []
    for i in range(6):
        row = json.loads(json.dumps(TOOLACE_ROW))
        row["conversations"][0]["value"] = f"weather question {i}"
        rows.append(from_toolace(row, i))
    ood_row = json.loads(json.dumps(TOOLACE_ROW))
    ood_row["system"] = ood_row["system"].replace("get_weather", "fetch_forecast")
    ood_row["conversations"][0]["value"] = "forecast please"
    ood_row["conversations"][1]["value"] = '[fetch_forecast(city="Paris")]'
    rows.append(from_toolace(ood_row, 99))

    names = holdout_names(rows, fraction=0.5, seed=0)
    splits = split(rows, names, dev_fraction=0.0)
    assert splits["ood"], "the held-out tool must produce OOD rows"
    report = leakage_report(splits, names)
    assert report["leaked_into_train"] == 0


def test_rename_parameters_updates_schema_and_call_together():
    import random

    record = from_toolace(TOOLACE_ROW, 0)
    variant = rename_parameters(record, random.Random(0))
    assert variant is not None
    new_name = variant.meta["renamed"].split("->")[1]
    assert new_name in variant.tools[0]["parameters"]["properties"]
    assert new_name in variant.calls[0]["arguments"]
    assert "city" not in variant.calls[0]["arguments"]


def test_distractors_do_not_change_the_expected_call():
    import random

    record = from_toolace(TOOLACE_ROW, 0)
    variant = add_distractors(record, random.Random(0), k=2)
    assert variant is not None
    assert len(variant.tools) > len(record.tools)
    assert variant.calls == record.calls
    assert len(set(variant.tool_names)) == len(variant.tools)


def test_drop_argument_only_fires_when_the_value_is_in_the_prompt():
    import random

    record = from_toolace(TOOLACE_ROW, 0)
    variant = drop_argument(record, random.Random(0))
    assert variant is not None
    assert variant.target == "text"
    assert "Paris" not in variant.user_message
    assert "city" in variant.answer

    off_prompt = from_toolace(
        {
            "system": TOOLACE_ROW["system"],
            "conversations": [
                {"from": "user", "value": "What is the weather in the capital of France?"},
                {"from": "assistant", "value": '[get_weather(city="Paris")]'},
            ],
        },
        1,
    )
    assert drop_argument(off_prompt, random.Random(0)) is None


def test_sharegpt_export_shape():
    record = from_toolace(TOOLACE_ROW, 0)
    row = to_sharegpt(record)
    assert row["conversations"][0]["from"] == "human"
    assert row["conversations"][1]["from"] == "function_call"
    assert json.loads(row["tools"])[0]["name"] == "get_weather"
