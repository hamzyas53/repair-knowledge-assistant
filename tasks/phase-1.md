# Phase 1 checkpoint

**Status: approved.** The user spot-checked Q-15 and Q-40 and explicitly approved Phase 1 before requesting Phase 2.

## Delivered

- Preserved the existing Python package, CLI, config and dependency declarations. Added strict top-level manifest array validation and tests for corpus integrity, invalid records, source rights, evidence resolution, split leakage, fingerprints and CLI exit status.
- Authored 60 fictional tickets, 12 manual pages and 48 evaluation cases. The manifest lists four approved synthetic sources and two public candidates reviewed for metadata and rights. The Epson guide is excluded and the Brother guide is pending clearance. The freeze contains no acquired public files.
- Added the [data card](../docs/data_card.md), [evaluation protocol](../docs/evaluation_protocol.md), [Windows quickstart](../README.md) and [persistent phase workflow](../AGENTS.md). Initialized local Git on `main` with an empty template. Verified Git ignores the graph, local environments and public PDF directory. Created no commits or remotes.

## Recorded checks

Windows x64, Python 3.11.9, Pydantic 2.14.4, pytest 8.4.2 and Ruff 0.17.8. The Python launcher was unavailable. A free official Python NuGet distribution in `.check-deps` supplied the interpreter. From the project root:

| Command | Observed result |
| --- | --- |
| `.\.check-deps\python311\tools\python.exe -m venv .venv` | Created a fresh local environment. |
| `.\.venv\Scripts\python.exe -m pip install -e '.[dev]'` | Installed the editable package and declared dependencies. |
| `.\.venv\Scripts\python.exe -m pip check` | No broken requirements found. |
| `.\.venv\Scripts\python.exe -m repair_assistant.cli validate-data` | Exit 0. 60 tickets, 25 unresolved, 12 manual pages, 48 questions, six fingerprints verified. Dev 12 (9 answerable, 3 unanswerable), test 36 (27 answerable, 9 unanswerable). |
| `.\.venv\Scripts\repair-assistant.exe validate-data` | Exit 0 with the same counts. |
| `.\.venv\Scripts\python.exe -m pytest` | 24 passed. |
| `.\.venv\Scripts\python.exe -m ruff check .` | All checks passed. Ruff excludes the ignored local tool environment. |
| `git check-ignore -v graphify-out/graph.json graphify-out/GRAPH_REPORT.md .check-deps/python-3.11.9.zip data/public/example.pdf` | Matched repository ignore rules for all four paths. |
| `git check-attr eol -- data/sources.json data/fingerprints.json data/evaluation/questions.jsonl data/synthetic/tickets.jsonl data/synthetic/manuals/lark.json` | Reported `lf` for each path. |

The author read all 48 assembled cases against the frozen evidence and checked the negative reasons and category totals. The user review checklist is in the [evaluation protocol](../docs/evaluation_protocol.md#gold-review-checklist). The [fingerprint ledger](../data/fingerprints.json) identifies the exact files to review. Example checks span Q-15 (two distinct sources), Q-39 (recorded outcome of an unresolved ticket), and Q-40 through Q-42 (ambiguous shared code).

## Graphify checkpoint

Loaded Ponytail full and the installed Graphify skill. The original Windows Graphify launcher pointed to an unavailable interpreter. Installed Graphify 0.9.131 into an ignored tool-only venv via `-m pip install graphifyy`. It warns that the installed skill text is from 0.9.112. The following version-specific CLI commands implement the skill's source-only, no-visualization workflow:

```powershell
$graphify = '.\.check-deps\graphify-env\Scripts\graphify.exe'
& $graphify extract src/repair_assistant --out . --code-only --no-cluster
& $graphify cluster-only src/repair_assistant --graph graphify-out/graph.json --no-label --no-viz
& $graphify diagnose multigraph --graph graphify-out/graph.json
```

All three commands exited 0. Detection reported five code files. The exported graph has 56 nodes, 90 edges and 12 communities. The exported graph diagnostic found zero missing, dangling, collapsed or self-loop edges. Both the graph and incremental manifest reference only the five package Python source files, with additional symbol nodes carrying no file location. The report records zero input and output model tokens. Its five `INFERRED` edges are structural heuristics from the tool. The local `graphify-out/graph.json` and `graphify-out/GRAPH_REPORT.md` are current.

After Git initialization the incremental extraction hit a permissions error reading the sandboxed global Git ignore file. The retry below found five unchanged Python files and left the outputs untouched. For this workspace use the same narrowly scoped command at substantial checkpoints. If files changed, rerun the clustering/report command above. Keep the same output and check the file scope again.

```powershell
& $graphify extract src/repair_assistant --out . --code-only --no-cluster --no-gitignore
```

## Gate and limitations

- **Phase 1 sign-off** was completed before Phase 2. The approved freeze remains unchanged.
- **Public corpus pending.** Retain the manifest decisions until permission and user review are available. Integrating public material requires a new evaluated freeze before comparisons.
- The fixtures are hand-authored with no generation script or seed. The automated evidence check establishes locator and literal fact integrity. Human review addresses meaning, completeness and near-duplicate grouping.
- Hosted neural validation and a hosted ML dependency lock are pending later-phase work. No retrieval or model performance has been measured. The Python dependency declarations use version ranges, and this checkpoint records the versions tested on one Windows environment.
