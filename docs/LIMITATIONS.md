# Known limitations and scientific pending items

## Scope

All bundled MK batch results are generated from simulations. They measure agreement between the current simulator and analysis pipeline; they are not clinical sensitivity, specificity, or patient-outcome evidence.

## MK

- Mechanism signatures and thresholds require calibration on sequencing-verified real strain panels.
- Conservative review/referral is a safety behavior, not an improvement in classification accuracy.
- Optional U-Net/FungalFM training and weights are outside the main executable path and outside this package.
- External-image support establishes an input pathway, not sim-to-real performance.

## HM

- PK parameters and free-fraction/protein-binding coefficients are model inputs requiring experimental and literature review.
- High-MIC serum-ladder quantification remains incomplete. Missing values are reported as unquantifiable, never counted as consistent.
- Simulated time-kill and Bliss-synergy values are not measured host-drug interactions.

## INSTR

- The default step-emulsification estimate is 132 µm / 1.2043 nL; the flow-focusing example is 85.2 µm / 0.324 nL. These are engineering estimates pending calibration.
- The nominal layout uses a 500 pL field while the default step-emulsification estimate differs; this inconsistency is explicitly warned, not silently unified.
- The 31/32-microchamber description, 62-anchor mapping, and MK/INSTR drug-ladder mapping require scientific/hardware confirmation.
- With frame 0 at t=0, 16 frames at 15-minute intervals span 225 minutes between first and last frames; 240 minutes is a nominal process duration. Current workflow timing remains pending confirmation.
- Mask parameters and layout files are drafts for engineering review/quotation, not manufacturing release approval.

## Operational notes

- A Starlette/httpx `TestClient` deprecation warning may appear; it is not a failed test.
- Reference JSON reports contain generation timestamps. Full reproduction ignores only that field during comparison.
