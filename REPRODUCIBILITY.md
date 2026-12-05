# Reproducibility and access

This repository exposes research source and saved scalar evidence. Its historical
models were trained, continued and evaluated; unrestricted independent scientific
replication is not established. Choose the route that matches the evidence you need.

## A. Explore and render the evidence

Python 3.11+ and the standard library are sufficient. From the source root:

```sh
python -I -B tools/render_evidence_table.py --input results/AGGREGATE_EVIDENCE.csv --output AGGREGATE_REVIEW.md
python -I -B tools/render_result_table.py
```

The first writes the requested new Markdown file; it refuses to overwrite its CSV
input. Use a different output path if you want to keep the checkout unchanged.
The second writes its 13-highlight/four-teacher-group presentation to stdout.
Neither recomputes a scientific score. [The 189-row data guide](results/README.md)
states units, scopes, missingness and the preserved 63 native rows.

The exact helpers/CSV/test inputs retain their earlier byte identities. Earlier
local validation rendered 189 rows and passed the native-surface assertion in
attempt 02; five remaining assertions and the legacy renderer passed in attempt 04.
This is reused Windows evidence across separate attempts, not a new uninterrupted
six-test run or a current Linux/macOS pass. The private closure preserves the
guard/temp-directory failures and unmeasured supervisor/CPU fields.

## B. Inspect source and explicit data-free contracts

[The code map](docs/IMPLEMENTATION.md) links actual classes/functions, objectives,
configs and verifiers. The following standard-library routes have bounded scope:

```sh
python -I -B tests/test_evidence_table.py
python -I -B tools/check_contracts.py
python -I -B tools/safe_cli_help.py scripts/c4_worker.py
python -I -B tools/safe_cli_help.py scripts/c4_gpu.py
```

The first names only the six aggregate contracts; it is not general test discovery.
check_contracts covers C4 execution contracts only. safe_cli_help checks selected
help routes, not actual training/evaluation. Prior contract/help evidence is reused
where exact inputs match; these commands were not rerun for documentation changes.
The manual [Saved evidence and source contracts](.github/workflows/cpu.yml)
workflow enumerates these checks, aggregate rendering and the unchanged legacy
reader on Ubuntu/Python 3.12. Actual run status and tested revision are recorded
in [GitHub Actions](https://github.com/ezedeem223/object-aware-video-world-models/actions/workflows/cpu.yml); a badge or successful
run does not certify a model. The .example file preserves the inactive template
role. No push/PR-triggered workflow or broad test discovery is configured.

## C. Reproduce historical neural execution with external assets

The [CPU technical guide](docs/CPU_QUICKSTART.md) records the editable pinned-source
environment and trusted C0 checkpoint requirement. Package installation with
dependencies=[] supplies source/contracts metadata, not Torch or a complete neural
runtime. CPython≥3.11 package eligibility differs from the actual historical
Windows CPython 3.12.4/Torch 2.5.0+cpu/NumPy 1.26.4 compatibility check. Its 63 installed
versions plus wheel 0.45.1 build tool are recorded; reconstructed offline artifacts
were not original vendor wheels or a distributable/security-certified lockfile.
Example online installation commands were not the offline method exercised.

The historical C0 result included 18 engineering fixtures, four tiny disposable
optimizer steps and one trusted-checkpoint H1 request primed with five synthetic
all-zero latent frames/four actions. It made no encoder call and produced 16 IDs
plus one finite decoded frame. There was no RGB input/target quality score or
retained research update. The earlier 29 non-neural checks are a different scope.
[Actual historical local validation](docs/LOCAL_RUNTIME_VALIDATION.md) distinguishes
these results from the current aggregate/source review.

R4/C3/C4 neural reproduction needs trusted weights/data, compatible dependencies,
rights and a fresh bounded resource decision. Raw observations, masks, model
checkpoints and original production grants are intentionally absent. Historical
entrypoints/configuration are inspectable; old grants are not reusable examples.
C4's complete historical Python/NumPy environment remains NOT_RECORDED. C0 CPU
versions cannot retroactively fill that gap. No present public checkpoint download,
unrestricted reproduction path or cross-platform guarantee is implied.

## What each evidence level establishes

| Level | Available evidence | Limit |
|---|---|---|
| File identity | Historical source maps and current release manifest | Exact bytes, not scientific correctness |
| Saved arithmetic |63 native rows, 189 aggregate records and original scalar verifier | Saved results, not a new experiment |
| Non-neural contracts | Enumerated scripts and exact prior receipts | Specific contracts only |
| Historical neural compatibility | Earlier restricted C0 CPU fixtures/H1; original training receipts | Not a fresh full-runtime test on every new snapshot |
| Independent scientific replication | Not established | New independently qualified train/evaluate evidence would be needed |

Use [evidence access](docs/EVIDENCE_ACCESS.md), [model card](MODEL_CARD.md),
[data card](DATA_CARD.md) and [current release status](docs/RELEASE_STATUS.md)
for asset boundaries. Original negative outcomes remain unchanged.
MIT terms cover only rights held, with the notices/exclusions in [NOTICE](NOTICE).
The publication check is limited to six named non-neural commands; no training,
inference or model-loading result is established by publishing this source.
