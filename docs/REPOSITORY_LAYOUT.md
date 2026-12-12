# Suggested repository layout

```text
afst-three-platforms/
├── .github/workflows/verify.yml   # clean-runner quick verification
├── docs/                          # reproduction, validation, limitations
├── examples/
│   ├── requests/                  # HTTP example payloads
│   └── reference_outputs/         # bundled reference JSON/MD/curves
├── mk_afst/                       # detection platform
│   ├── mk_afst/
│   ├── tests/
│   └── webapp/
├── hm_afst/                       # host-mimetic platform
│   ├── hm_afst/
│   ├── tests/
│   └── webapp/
├── instr_afst/                    # instrument digital twin
│   ├── dt/
│   ├── tests/
│   └── webapp/
├── scripts/reproduce_mk.py
├── release_metadata/              # templates and publication checklist
├── verify_release.py
├── requirements.txt
└── SHA256SUMS.txt
```

Do not commit generated `runs/`, `verification_output/`, virtual environments, caches, databases, or model weights accidentally created by optional experiments.
