"""Versioned Arrow schema contract for current delivery Parquet files."""
from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_VERSION = "mcp-grpo-v1"
TOP_LEVEL_FIELDS = ("data_source", "prompt", "response", "reward_model", "extra_info")
REWARD_NAMES = (
    "mcp_component_format",
    "mcp_subjective",
)


def validate_delivery_schema(path: str | Path) -> list[str]:
    """Return all physical schema contract violations for one delivery file."""
    schema = pq.read_schema(path)
    errors: list[str] = []
    if tuple(schema.names) != TOP_LEVEL_FIELDS:
        errors.append(f"top-level fields must be {TOP_LEVEL_FIELDS}, got {tuple(schema.names)}")
    if tuple(schema.names) != TOP_LEVEL_FIELDS:
        return errors
    expected_types = {"data_source": pa.string(), "response": pa.string()}
    for name, expected in expected_types.items():
        field = schema.field(name)
        if field.type != expected:
            errors.append(f"{name} must be {expected}, got {field.type}")
        if not field.nullable:
            errors.append(f"{name} must remain nullable in {SCHEMA_VERSION}")
    prompt_field = schema.field("prompt")
    prompt = prompt_field.type
    prompt_ok = pa.types.is_list(prompt) and tuple(prompt.value_type.names) == ("content", "role")
    if not prompt_ok:
        errors.append("prompt must be list<struct<content:string, role:string>>")
    elif any(field.type != pa.string() or not field.nullable for field in prompt.value_type):
        errors.append("prompt content/role must be nullable strings")
    if not prompt_field.nullable:
        errors.append(f"prompt must remain nullable in {SCHEMA_VERSION}")
    reward_model_field = schema.field("reward_model")
    reward_model = reward_model_field.type
    if not pa.types.is_struct(reward_model) or reward_model.names != ["_placeholder"]:
        errors.append("reward_model must contain only physical _placeholder")
    elif reward_model.field("_placeholder").type != pa.string():
        errors.append("reward_model._placeholder must be string")
    if not reward_model_field.nullable:
        errors.append(f"reward_model must remain nullable in {SCHEMA_VERSION}")
    extra_field = schema.field("extra_info")
    extra = extra_field.type
    required_extra = {
        "current_date", "current_time", "label", "rewards", "split", "user_query",
    }
    if not pa.types.is_struct(extra) or not required_extra.issubset(extra.names):
        errors.append(f"extra_info missing fields: {sorted(required_extra - set(extra.names))}")
        return errors
    if not extra_field.nullable:
        errors.append(f"extra_info must remain nullable in {SCHEMA_VERSION}")
    for name in required_extra - {"rewards"}:
        field = extra.field(name)
        if field.type != pa.string() or not field.nullable:
            errors.append(f"extra_info.{name} must be nullable string")
    rewards = extra.field("rewards").type
    if set(rewards.names) != set(REWARD_NAMES):
        errors.append(f"rewards fields must contain {REWARD_NAMES}, got {tuple(rewards.names)}")
        return errors
    for name in REWARD_NAMES:
        reward = rewards.field(name).type
        if tuple(reward.names) != ("kwargs", "weight"):
            errors.append(f"{name} must contain kwargs then weight")
            continue
        if reward.field("weight").type != pa.float64():
            errors.append(f"{name}.weight must be double")
        kwargs = reward.field("kwargs").type
        if not pa.types.is_struct(kwargs) or "_placeholder" not in kwargs.names:
            errors.append(f"{name}.kwargs must contain physical _placeholder")
    return errors


def validate_delivery_row(row: dict, row_index: int) -> list[str]:
    """Return semantic contract violations for one materialized Parquet row."""
    prefix = f"row {row_index}"
    errors: list[str] = []
    if row.get("data_source") != "mcp_eval":
        errors.append(f"{prefix}: data_source must be mcp_eval")
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or len(prompt) != 1:
        errors.append(f"{prefix}: prompt must contain exactly one message")
    elif prompt[0].get("role") != "user" or not isinstance(prompt[0].get("content"), str):
        errors.append(f"{prefix}: prompt must be one user message with string content")
    elif not prompt[0]["content"].strip():
        errors.append(f"{prefix}: prompt content must be non-empty")
    if not isinstance(row.get("response"), str):
        errors.append(f"{prefix}: response must be string")
    if row.get("reward_model") != {"_placeholder": ""}:
        errors.append(f"{prefix}: reward_model must be the physical placeholder")
    info = row.get("extra_info")
    if not isinstance(info, dict):
        return errors + [f"{prefix}: extra_info must be dict"]
    current_time = info.get("current_time")
    current_date = info.get("current_date")
    if not isinstance(current_time, str) or not isinstance(current_date, str):
        errors.append(f"{prefix}: current_time/current_date must be strings")
    elif current_time != current_date:
        errors.append(f"{prefix}: current_date must mirror current_time")
    forbidden = {"gemma_score", "score_audit", "scoring_audit", "m6o_score"}
    present = sorted(forbidden.intersection(info))
    if present:
        errors.append(f"{prefix}: scoring audit fields are forbidden: {present}")
    rewards = info.get("rewards")
    if not isinstance(rewards, dict) or set(rewards) != set(REWARD_NAMES):
        errors.append(f"{prefix}: rewards must contain exactly {REWARD_NAMES}")
        return errors
    for name in REWARD_NAMES:
        reward = rewards[name]
        if not isinstance(reward, dict) or not isinstance(reward.get("weight"), (int, float)):
            errors.append(f"{prefix}: {name}.weight must be numeric")
            continue
        kwargs = reward.get("kwargs")
        if not isinstance(kwargs, dict) or "_placeholder" not in kwargs:
            errors.append(f"{prefix}: {name}.kwargs must contain _placeholder")
    return errors


def validate_delivery_file(path: str | Path) -> list[str]:
    """Validate both Arrow schema and every row's semantic delivery contract."""
    errors = validate_delivery_schema(path)
    if errors:
        return errors
    for index, row in enumerate(pq.read_table(path).to_pylist()):
        errors.extend(validate_delivery_row(row, index))
    return errors


def assert_delivery_schema(path: str | Path) -> None:
    errors = validate_delivery_schema(path)
    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors))
