# CPU technical reproduction

## Immediate aggregate inspection: no installation or model

From the extracted source root, Python 3.11+ is sufficient for the two commands
in the [results guide](../results/README.md). They read released scalar CSVs;
the additive renderer preserves 189 rows and explicit missingness. The current
local checks completed without Torch, weights or network. These commands work
from a source directory; a package installation is unnecessary.

The neural setup below is a historical compatibility route. Its online download
commands are examples, not the offline method actually exercised, and were not
run in this presentation pass. The source/contracts package declares no neural
runtime dependencies; installing it alone cannot provide the protected route.

Beyond the immediate standard-library evidence route, this source records
historical Torch-dependent engineering fixtures and a technical request from
an externally supplied trusted C0 checkpoint. Neither is an independent repetition of the research experiment.
No weights, game observations, ROMs, production resource grants or personal
records are included. The registered C0 route is D1/vocabulary 64/16IDs per
frame, four Transformer layers of width 128; it is distinct from the R4/FSQ
vocabulary 512/64IDs route used by C3/C4.

## Set up a source checkout

Use CPython 3.12, Git and an isolated virtual environment. The recorded CPU
environment is in environment/C0_HISTORICAL_INSTALLED_DISTRIBUTIONS.txt;
environment/CPU_RUNTIME_BUILD_TOOLS.txt declares the build-only extra. The
historical versions are a recorded compatibility environment, not a guarantee
of current package security or cross-platform wheels. Install an appropriate
official CPU PyTorch build before the remaining dependencies.

```text
python -m venv .venv
.venv/Scripts/python -m pip install --upgrade pip
.venv/Scripts/python -m pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r environment/C0_HISTORICAL_INSTALLED_DISTRIBUTIONS.txt
.venv/Scripts/python -m pip install -r environment/CPU_RUNTIME_BUILD_TOOLS.txt
git clone https://github.com/ParamThakkar123/simulusion sources/simulusion
git -C sources/simulusion checkout --detach 4637ad570797ac39bd4c539af3782eb2c3fad8e5
.venv/Scripts/python -m pip install --no-build-isolation --no-deps -e .
```

On Unix use .venv/bin/python. Keep the upstream checkout clean at the exact
pin; the adapter verifies Git identity. Editable installation is deliberate:
the historical implementation resolves configs and the attributed upstream
checkout relative to its source tree. A normal wheel without those resources
is not a complete neural installation. Do not pip-install all upstream extras
or accept ROM downloads to run these technical checks.

## Historical C0 neural engineering fixtures (Torch required)

```text
.venv/Scripts/python -I -B -m unittest discover -s tests -p test_c0_execution.py -v
.venv/Scripts/python -I -B scripts/smoke_c0_public.py
```

The 18 C0 checks include synthetic pixel/gate/sampling/causality-denominator
contracts, actual native teacher logits and four tiny disposable Transformer
optimizer updates across a scheduled two-plus-two checkpoint restoration.
These temporary updates are not retained research training. The fixture uses
a one-layer/width 16 model to check engineering logic; the trained C0 request
below keeps the full original four-layer/width 128 architecture. Historical
retained training is not rerun. The source-only rejection test checks that
production grants are absent.

## One trained-model compatibility request

```text
.venv/Scripts/python -I -B tools/c0_technical_h1.py --checkpoint PATH_TO_TRUSTED_C0_FINAL.pt --sha256 TRUSTED_SHA256 --output NEW_PRIVATE_OUTPUT_DIRECTORY
```

Supply only a trusted checkpoint whose identity was established independently.
The entrypoint checks its hash, uses weights_only CPU loading, restores the
registered architecture strictly, primes five synthetic token frames/four
actions, adds one action, generates 16IDs and decodes one 64 x 64 frame. It checks
encoder calls 0, decoder calls 1, complete cache cursor 84 to 101, finite FP32 CPU
pixels and unchanged model/checkpoint state. The saved synthetic-context image
has no target: prediction quality is NOT_MEASURED. A single request is not a
latency benchmark. No encoder data, future targets, emulator, ROM, optimizer,
GPU or source collection is involved. Model artifacts remain restricted.

## What was actually validated locally

Read [LOCAL_RUNTIME_VALIDATION.md](LOCAL_RUNTIME_VALIDATION.md) for actual results, resource boundaries
and the final snapshot identity. Example dependency-download commands above
were not executed during the offline local check. That check reconstructed
RECORD-verified installed distributions; it did not obtain original vendor
wheels or prove a universal clean-machine installation. ALE ROM payloads were
excluded without reading them. Unknown historical C4 Python/NumPy fields stay
NOT_RECORDED; a compatible C0 CPU environment cannot retrospectively fill them.
