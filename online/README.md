# Online MCP Judge 1.0.1

The online variant parses a structured Markdown prompt containing the user question, public context, and candidate MCP cards. It normalizes `[MCP-1]`/`[MCP_1]` references, checks format rules, and applies the same single-call subjective scoring contract as the nearline judge.

```bash
python3 -m pip install -e '.[dev]'
pytest -q
```

Use `examples/online_input_example.jsonl.example` as a schema example. Keep live logs, URLs and model credentials outside this repository.

