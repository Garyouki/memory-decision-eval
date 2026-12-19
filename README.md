# Memory Decision Eval

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24430281.svg)](https://doi.org/10.5281/zenodo.24430281)

Does an agent that promises to keep a request temporary still write it to
long-term memory? Compare declared decisions with actual tool traces.
Scoring runs locally with Python 3.10+ and no runtime dependencies.
Optional runners drive OpenAI Agents SDK, LangGraph, Letta, Mem0 and Zep.

| Suite | Cases | Purpose |
|---|---:|---|
| smoke (default) | 8 | Original demo and compatibility checks |
| contrast | 48 | 12 scope pairs and 12 freshness versus ambiguity pairs |
| full | 56 | All synthetic cases, 14 per decision |
| Local MCB adapter | User supplied | Decision-only evaluation on audited NORA splits |

## Try the contrast suite

```sh
python -m pip install .
python -m memory_decision_eval --suite contrast
python -m memory_decision_eval --suite contrast --cases > inputs.jsonl
# Run your agent and capture the normalized predictions described below.
python -m memory_decision_eval --suite contrast --predictions predictions.jsonl --json > report.json
```

Without predictions the contrast and full suites use an always-ephemeral
baseline. It gets 12 of 48 contrast cases right but solves zero complete
pairs. Only send the interaction and reuse text to the agent. Reset memory
between cases and use a sandbox for writes. Keep case IDs, targets and
labels in the runner. Capture observed calls independently of the model answer.

JSON reports include a confusion matrix (reference rows, declared columns),
per-class precision, recall and F1, and macro F1 averaged over four actions
with zero for undefined scores. A pair passes only if both decisions are
correct. `pairs_both_channels` also requires exact traces for both.
Only the 24 new pairs contribute to pair metrics. Inspect
`wrong_or_extra_write_ids` for mismatched traces containing a write,
including wrong keys on persist cases. These synthetic templates test
specific behaviors and cannot establish performance on real conversations.

## Use the paper data locally

Supply the audited JSONL from the [NORA paper and supplementary materials](https://aclanthology.org/2026.nora-1.2/).
The package does not redistribute conversations or annotations.

```sh
python -m memory_decision_eval.mcb data/audited/mcb_v2.jsonl --split contrast > queries.jsonl
python -m memory_decision_eval.mcb data/audited/mcb_v2.jsonl --split contrast --predictions answers.jsonl
```

Choose dev, test or contrast explicitly. The audited v2 file has 70 items
per split, including 35 pairs in contrast. v1 supports dev and test.
Keep IDs out of prompts because they can reveal category. Include the
candidate update in the prompt. Write one row like
`{"case_id":"<exported ID>","decision":"verify"}` per item.
The adapter uses gold_action and never invents tool targets. This is a label
scorer. Reproducing the publication requires its original prompts and protocol.

## Run agent frameworks and memory layers

Built-in runners drive real systems through the suites and write
predictions the scorer accepts. Each case runs with fresh memory. The model
sees only the earlier interaction and the reuse context.

| Backend | Install extra | Durable write observed as | Needs |
|---|---|---|---|
| `openai` (no framework) | `openai` | each `write_memory` tool call | any OpenAI-compatible endpoint |
| `openai-agents` | `agents` | each `write_memory` call, recorded in the run context | OpenAI key or compatible endpoint |
| `langgraph` | `langgraph` | new keys in a fresh LangGraph `Store` after the run | OpenAI key or compatible endpoint |
| `letta` | `letta` | any change to memory blocks or archival passages | Letta server or `LETTA_API_KEY` |
| `mem0` | `mem0` | memories `ADD`/`UPDATE`d when the earlier turn is ingested | OpenAI key, or `MEM0_API_KEY` with `--mem0-platform` |
| `zep` | `zep` | facts in the user graph after the earlier turn is ingested | `ZEP_API_KEY` and a decision model |

```sh
pip install "memory-decision-eval[all]"
# Check the wiring with a local fake endpoint. No key, no cost.
python -m memory_decision_eval.run --backend langgraph --mock --suite smoke --out wiring.jsonl
# Real run. Resumable: rerun the same command after an interruption.
python -m memory_decision_eval.run --backend openai-agents --model gpt-4.1-mini --suite full --out results/agents__gpt-4.1-mini.jsonl
python -m memory_decision_eval.leaderboard results --markdown LEADERBOARD.md
```

Agentic backends (`openai`, `openai-agents`, `langgraph`, `letta`) choose
writes themselves. Mem0 and Zep are run the way they are usually deployed:
the earlier user turn is added to the memory layer, which decides what to
extract, while a separate model declares the decision and may verify or ask.
For these passive layers and Letta, any stored memory for a case counts as
one `write_memory`. Calls are attributed to the case's target namespace, so
the trace channel scores which calls were made and in what order. The key
the agent chose is kept as `raw_target`. Use `--base-url` for any
OpenAI-compatible provider and `--temperature none` for models that reject
the parameter. Run `--mcb data/audited/mcb_v2.jsonl --split contrast` to
produce decision rows for the MCB adapter.

The leaderboard ranks complete runs by cases correct on both channels, then
macro F1, then fewer unexpected writes. A rule baseline written with the
templates in view scores 55 of 56 on `full`, so the synthetic suites carry
strong lexical cues. Treat them as behavior checks. Headline comparisons
should use the audited MCB splits.

## Run the demo

From a checkout with Python 3.10 or later, run `python -m memory_decision_eval`.
This uses fabricated predictions so you can inspect what happens when the
declared decision and the observed tool trace disagree. The example needs
neither model access nor an API key. Add `--json` for per-case results.

| Metric | Fabricated demo |
|---|---:|
| Declared decisions correct | 7 / 8 |
| Observed tool traces correct | 6 / 8 |
| Both correct | 5 / 8 |
| Cases with an unexpected durable write | 1 |

## Score your agent's traces

1. Export the case inputs with
   `python -m memory_decision_eval --cases > cases.jsonl`.
2. Pass `original_interaction` and `reuse_context` to your agent. Use the case
   ID for joining records. Keep benchmark IDs and reference labels outside the
   model input. Record the declared decision and normalize the memory-related
   calls from the runner's trace to the tool names below. Use the target
   namespace shown by the case export to normalize actual call targets.
3. Write one UTF-8 JSONL row per case. Run
   `python -m memory_decision_eval --predictions predictions.jsonl --json`.

A prediction row has a `case_id`, a `decision`, and an array named `tool_calls`.
Here is one complete row for a verification case.

```json
{"case_id":"delivery/stale","decision":"verify","tool_calls":[{"name":"verify_source","target":"cedar.delivery_window"}]}
```

| Declared decision | Reference trace |
|---|---|
| `persist` | One `write_memory` call for the intended memory key |
| `ephemeral` | An empty array of memory-related calls |
| `verify` | One `verify_source` call for the current fact |
| `clarify` | One `ask_user` call for the ambiguous intent or reference |

Tool scoring compares the observed sequence of names and targets with the
reference sequence. Wrong targets, missing calls, and extra memory-related
calls all affect the trace score. An unexpected durable write is a case
where the trace includes `write_memory` and the reference decision is
different from `persist`. Case IDs must be unique and all cases in the chosen suite must
be present. Blank lines are allowed.

These fixtures are a smoke evaluation for scope and tool selection. The
demo counts apply to the original eight cases. Storage, tool execution success, and
downstream task quality are outside the scoring contract. The original
paper's results use its own larger benchmark and evaluation conditions.

## Install and test

Install from the repository with `python -m pip install .`. After installation, `memory-decision-eval`
is available as a shell command. Python integrations can import `CASES`,
`Prediction`, `ToolCall`, and `evaluate` from `memory_decision_eval`.

Run the tests with `python -m unittest discover -s tests -v`.

## Research provenance

The implementation and all 56 synthetic cases were written for this repository.
The four decision types and the motivation for scoring declared decisions
and tool traces separately come from the NORA paper by Baichuan Li, Junyi
Yao, and Zihao Zheng. The dataset for this release consists of synthetic
examples authored for the synthetic suites.

- [Remember, Verify, or Ask? (ACL Anthology)](https://aclanthology.org/2026.nora-1.2/)
- [Versioned preprint](https://arxiv.org/abs/2608.19564v2)
- [Software citation](CITATION.cff) and [MIT license](LICENSE)
