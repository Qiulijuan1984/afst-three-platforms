# AFST Digital Twins: MK, HM, and INSTR

Research code for a digital-twin-first antifungal susceptibility testing (AFST) workflow.

- **MK (`mk_afst`)**: simulated single-cell imaging, segmentation/tracking, morphodynamic features, MIC calling, mechanism classification, uncertainty/referral, early readout, PK/PD reporting, and a data lake.
- **HM (`hm_afst`)**: serum-shift, dynamic-exposure, and neutrophil co-culture simulations.
- **INSTR (`instr_afst`)**: droplet/flow calculators, chip-layout and photomask-parameter drafts, workflow orchestration, and a bill of materials.

> **Research simulation only.** The code and reference outputs are not clinical evidence, diagnostic devices, prescriptions, or fabrication approval. No patient data are included.

Chinese guide: [README_zh.md](README_zh.md).

## Verified environment

The recorded release verification uses **Python 3.13.16** and the exact package versions in [`requirements.txt`](requirements.txt). PyTorch and optional deep-learning training experiments are **not** required by the main pipeline.

## Install

Use a new virtual environment. On Windows:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS/Linux, create the environment with `python3.13 -m venv .venv` and activate `.venv/bin/activate`.

## Reproduce

From the repository root:

```bash
# Quick: MK representative samples + all unit tests + three live Web services + API checks
python verify_release.py

# Full: rerun all 18 MK batches and compare every report with the bundled reference
python verify_release.py --full
```

Use `--output-dir PATH` to select a new evidence directory. The default is `verification_output/<timestamp>`. Existing non-empty output directories are rejected to prevent mixing old and new results.

The full MK comparison ignores only `generated_at`; other report fields are compared after JSON serialization. A passing run writes `joint_results.json`, platform logs, reproduced reports, and detailed MK metrics.

## Run the Web applications

Open three terminals from the repository root:

```bash
cd mk_afst
python -m uvicorn --factory webapp.app:create_app --host 127.0.0.1 --port 8000
```

```bash
cd hm_afst
python -m uvicorn webapp.app:app --host 127.0.0.1 --port 8001
```

```bash
cd instr_afst
python -m uvicorn webapp.app:app --host 127.0.0.1 --port 8002
```

Open `http://127.0.0.1:8000`, `:8001`, and `:8002`. Interactive API documentation is available at `/docs` on each service.

## CLI examples

```bash
cd mk_afst
python -m mk_afst.pipeline demo --mechanism WT --seed 42
```

```bash
cd hm_afst
python -m hm_afst.pipeline demo --mechanism WT --seed 42 --module all
python -m hm_afst.pipeline batch
```

INSTR is exercised through its documented HTTP API; request examples are in [`examples/README.md`](examples/README.md).

## Repository contents

- `mk_afst/`, `hm_afst/`, `instr_afst/`: source, Web applications, and tests.
- `scripts/reproduce_mk.py`: standalone MK reproduction and reference comparison.
- `verify_release.py`: joint three-platform verification.
- `examples/reference_outputs/`: 18 MK reference batches plus HM/INSTR reference responses.
- `docs/`: reproduction, validation, scope, and known limitations.
- `release_metadata/`: templates and the publication checklist; placeholders are not release metadata.

The optional U-Net/FungalFM weights, model-training corpora, literature images, single-file executables, and historical audit evidence are not part of this public code package.

## Integrity

`SHA256SUMS.txt` covers the packaged source, documentation, examples, and reference outputs. After downloading, run a SHA-256 checker against that file. The outer ZIP also has a separate `.sha256.txt` checksum.

## Before public GitHub publication

Authors must select a license, confirm authorship/citation metadata and the release tag, add the repository URL/DOI, and review anonymity. Placeholder templates are intentionally not presented as finalized license, citation, DOI, or online-release claims. See [`release_metadata/RELEASE_CHECKLIST.md`](release_metadata/RELEASE_CHECKLIST.md).
