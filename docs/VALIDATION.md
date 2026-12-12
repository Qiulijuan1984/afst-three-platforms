# Recorded release validation

Date: 2026-12-11  
Mode: full, in the assembled three-platform source tree  
Python: 3.13.16  
Overall result: **PASS**

## Automated and live checks

- Unit tests: **MK 32/32, HM 16/16, INSTR 42/42** (90 total). INSTR emits one Starlette/httpx TestClient deprecation warning.
- MK: all **18/18** batches rerun; every generated `report.json` matches the bundled reference after removing only `generated_at`.
- Three Web applications started concurrently and returned HTML with HTTP 200.
- MK Web and direct-pipeline reports at seed 42 matched field by field after removing `generated_at`.
- HM Web and CLI PK results at seed 42 matched; module selection and invalid-input responses passed.
- INSTR: 11 nominal endpoints returned HTTP 200 and 11 invalid-input cases returned HTTP 422.
- The INSTR layout skeleton was readable by the MK external-layout loader: 32 chamber records, three drugs, 16 frames, 15-minute interval. Scientific/hardware mapping remains pending.
- Services were stopped after verification.

## Recomputed MK simulation metrics

| Metric | Result | Denominator |
|---|---:|---|
| Essential agreement | 53/54 (98.15%) | 54 drug-level results, including censored-range checks |
| Mean absolute log2 deviation | 0.3886 | 48 numerical MIC results |
| Exact MIC agreement | 27/48 (56.25%) | Quantitative results only |
| S/R category agreement | 44/48 (91.67%) | Quantitative results only |
| Two-hour early agreement | 48/48 (100.00%) | Quantitative, early-callable results; six censored results excluded |
| Mechanism recognition | 15/18 (83.33%) | 18 simulated strains |
| Mechanism review | 4/18 | Conservative referral |
| Nonzero-width UQ intervals | 35/48 | Quantitative results |
| UQ review | 40/54 | Conservative referral |

The three mechanism errors are two efflux_CDR → ERG11_overexp calls and one ERG11_overexp → MDR call. All three are low-confidence and flagged for review. Referral is not counted as improved accuracy.

Observed MK end-to-end times in this run ranged from **29.2 to 37.8 s** per simulated 31-chamber batch (mean 32.0 s), on this Windows CPU environment. Runtime is environment-dependent and is not a clinical turnaround measurement.

## HM status

- Full WT/seed-42 example: micafungin RPMI MIC 0.06 µg/mL, serum shift 16×, simulated 48-hour change 4.0225 log.
- Batch status: **incomplete**.
- Fluconazole: 6 consistent, 0 unquantifiable, 0 inconsistent under the prespecified within-two-fold check.
- Micafungin: 4 consistent, 2 unquantifiable, 0 inconsistent. Missing values are not counted as passes.

## INSTR status

- Step-emulsification example: 132 µm, 1.2043 nL.
- Flow-focusing example: 85.2 µm, 0.324 nL.
- Flow example: 1183.68 µL/h; Reynolds number 4.87111.
- Layout compatibility: `pending_scientific_confirmation`.
- Workflow timing: `pending_scientific_confirmation`; total orchestration timeline 252 min.

These are model and software verification results, not clinical or physical-device validation. See `LIMITATIONS.md`.

A machine-readable, path-free summary is provided at `validation/joint_regression_summary.json`. Raw logs and generated reports are retained in the separate internal handoff package.
