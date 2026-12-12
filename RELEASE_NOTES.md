# Reviewer code package — release notes

Status: locally assembled and validated; **GitHub tag, repository URL, license and DOI are pending author confirmation**.

## Included

- Final MK/HM/INSTR main-path source, tests and Web applications.
- Exact Python dependencies, CLI/HTTP examples, and one-command quick/full verification.
- Eighteen MK reference batches (54 files), HM and INSTR reference responses.
- Recomputed metrics, known limitations, SHA-256 manifest, and a GitHub Actions quick-verification workflow.

## Recorded full verification

- 90/90 automated tests passed (32 MK + 16 HM + 42 INSTR).
- 18/18 MK reports reproduced with no reference-field mismatches after excluding `generated_at`.
- Three Web services ran concurrently; fixed-seed, invalid-input and layout-schema checks passed.
- MK EA: 53/54 (98.15%); mechanism: 15/18 (83.33%); early agreement: 48/48 quantitative cases.
- HM batch remains honestly `incomplete`; INSTR layout/timing remain `pending_scientific_confirmation`.

## Not included

Patient data, literature/clinical image corpora, optional model weights/training experiments, single-file executables, internal manuscript recommendations, failed historical candidates, and raw audit videos.

Before publication, complete `release_metadata/RELEASE_CHECKLIST.md`. This file does not assert an online release or assign a version/DOI.
