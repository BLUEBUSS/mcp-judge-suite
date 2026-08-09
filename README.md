# MCP Judge Suite

This directory contains two related implementations for evaluating intelligent-component (MCP) mounting and guide quality:

- `nearline/` (`2.0.1`): batch conversion from logs/workbooks to Parquet, deterministic component-format checks, and one subjective Judge call for mount decision, fluency, relevance, and repetition.
- `online/` (`1.0.1`): online prompt parser and the corresponding format/subjective scorers for live-style inputs.

Both variants use the same safety boundary: no production endpoint or token is stored in YAML. Pass `--llm-url`, `--llm-key`, and `--llm-model` at runtime, or adapt the environment in your deployment wrapper.

## Nearline quick start

```bash
cd nearline
python3 -m pip install -e '.[dev]'
pytest -q
python3 -m runner.cli score --parquet data/example.parquet \
  --configs configs/score_mcp_component_format.yaml configs/score_mcp_subjective.yaml \
  --llm-url https://example.invalid/v1/chat/completions \
  --llm-key "$MCP_JUDGE_KEY" --llm-model judge-model
```

The repository intentionally omits `data/`; use `converter/log_to_parquet.py` or `converter/xlsx_to_parquet.py` with a private input file.

## Online quick start

```bash
cd online
python3 -m pip install -e '.[dev]'
pytest -q
python3 -m runner.cli score --parquet data/example.parquet \
  --configs configs/score_online_mcp_format.yaml configs/score_online_mcp_subjective.yaml \
  --llm-url https://example.invalid/v1/chat/completions \
  --llm-key "$MCP_JUDGE_KEY" --llm-model judge-model
```

See `online/examples/online_input_example.jsonl.example` for the public input contract. It is a synthetic illustration, not an evaluation export.

