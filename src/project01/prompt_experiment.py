"""M17 prompt intervention; the original M14 runtime remains unchanged."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from project01 import intent_slots as nlu

CONTEXT_LIMIT = 4096
SPEC_PATH = nlu.ROOT / "configs/m17-enhanced-v1.json"


def load_spec(path: Path = SPEC_PATH) -> dict:
    spec = json.loads(path.read_text())
    labels = nlu.load_labels(nlu.DEFAULT_LABELS)
    if set(spec["intents"]) != set(labels["intents"]) or set(spec["slots"]) != set(labels["slots"]):
        raise ValueError("enhanced prompt must define exactly the existing vocabulary")
    if len(spec["demonstrations"]) != 6:
        raise ValueError("M17 fixes six traceable training demonstrations")
    for row in spec["demonstrations"]:
        inspected = nlu.inspect_response(
            nlu.canonical_json({"intent": row["intent"], "slots": row["slots"]}),
            row["utterance"],
            labels,
        )
        if not inspected["valid"]:
            raise ValueError("invalid source demonstration")
    return spec


def messages(text: str, variant: str, labels: dict, spec: dict | None = None) -> list[dict]:
    if variant == "original":
        return nlu.make_messages(text, labels)
    if variant != "enhanced":
        raise ValueError("unknown prompt intervention")
    spec = spec or load_spec()
    header = (
        spec["instructions"] + '\nJSON form: {"intent":"label","slots":'
        '[{"name":"label","value":"text"}]}\nIntent definitions:\n'
    )
    header += "\n".join(f"{key}: {value}" for key, value in sorted(spec["intents"].items()))
    header += "\nSlot definitions:\n"
    header += "\n".join(f"{key}: {value}" for key, value in sorted(spec["slots"].items()))
    result = []
    for i, row in enumerate(spec["demonstrations"]):
        result.append(
            {
                "role": "user",
                "content": (header + "\n" if i == 0 else "")
                + "Command: "
                + nlu.canonical_json(row["utterance"]),
            }
        )
        result.append(
            {
                "role": "assistant",
                "content": nlu.canonical_json({"intent": row["intent"], "slots": row["slots"]}),
            }
        )
    result.append(
        {
            "role": "user",
            "content": spec.get(
                "final_instructions",
                "Use the same definitions and JSON contract. Output JSON only.",
            )
            + " Command: "
            + nlu.canonical_json(text),
        }
    )
    return result


def tokens(tokenizer, text: str, variant: str, labels: dict, spec: dict) -> list[int]:
    result = tokenizer.apply_chat_template(
        messages(text, variant, labels, spec),
        tokenize=True,
        add_generation_prompt=True,
        truncation=False,
        return_dict=False,
    )
    if not isinstance(result, list) or not result or not all(type(x) is int for x in result):
        raise ValueError("expected complete prompt token IDs")
    if len(result) + nlu.GENERATION["max_tokens"] > CONTEXT_LIMIT:
        raise ValueError("M17 context guard exceeded; no truncation permitted")
    if variant == "original" and result != nlu.prompt_tokens(tokenizer, text, labels):
        raise ValueError("original prompt differs from M14")
    return result


def token_hash(ids: list[int]) -> str:
    return hashlib.sha256(nlu.canonical_json(ids).encode()).hexdigest()
