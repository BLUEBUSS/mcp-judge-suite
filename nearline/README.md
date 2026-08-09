# Nearline MCP Judge 2.0.1

The nearline runner evaluates batches of model responses in two stages:

1. `MCPComponentFormatScorer` performs deterministic format and mounting checks.
2. `MCPSubjectiveScorer` makes one structured LLM call for mount intent, fluency, relevance, and repetition, with deterministic repeat-overlap protection.

The runner emits row-level details plus precision, recall, F1 and accuracy metrics. Configuration files contain empty endpoint/key fields by design; CLI overrides are required for a real model call.

```bash
python3 -m pip install -e '.[dev]'
pytest -q
```

