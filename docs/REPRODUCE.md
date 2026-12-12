# Reproduction guide

## 1. Clean environment

Use Python 3.13.16 for the recorded environment. Install only `requirements.txt`; the main workflow does not download model weights or require PyTorch.

```bash
python -m pip install -r requirements.txt
```

## 2. Quick verification

```bash
python verify_release.py --output-dir verification_output/quick
```

This runs:

1. MK: 32 tests and two representative end-to-end simulations.
2. HM: 16 tests, full/PK-only Web panels, invalid-input responses, batch validation, and Web/CLI fixed-seed equality.
3. INSTR: 42 tests, 11 nominal endpoints, 11 invalid-input cases, and layout/timing status checks.
4. All three Web applications concurrently on dynamically allocated loopback ports.
5. MK Web versus direct-pipeline equality at seed 42 after removing `generated_at`.
6. Loading the INSTR `layout.json` skeleton through the MK external-layout reader.

The layout check establishes schema readability only. It does not resolve the documented scientific/hardware mapping questions.

## 3. Full 18-batch reproduction

```bash
python verify_release.py --full --output-dir verification_output/full
```

The MK reproduction script derives the versioned seeds, runs all 18 simulated strains, and compares each newly written `report.json` with `examples/reference_outputs/mk_runs_release/<batch>/report.json`.

Only `generated_at` is removed before comparison. Any other report-field difference is a failure. The summary is written to `joint_results.json`; detailed recomputed metrics are in `mk_metrics_detailed.json`.

## 4. Run MK alone

```bash
python scripts/reproduce_mk.py --out verification_output/mk_only --reference examples/reference_outputs/mk_runs_release --full
```

Omit `--full` for two representative samples. Do not point `--out` at the bundled reference directory.

## 5. External images

MK accepts an external sample directory containing `layout.json` and `images/<chamber_id>/*`. See `mk_afst/DATA_SPEC.md` for the schema. No patient images or external experimental corpus are bundled.

## 6. Expected non-success statuses

A software verification can pass while a scientific validation remains incomplete:

- HM batch validation: `status=incomplete` because some micafungin shifts are unquantifiable.
- INSTR layout compatibility and workflow timing: `pending_scientific_confirmation`.
- HM/INSTR numerical outputs are model outputs, not measured clinical or hardware performance.
