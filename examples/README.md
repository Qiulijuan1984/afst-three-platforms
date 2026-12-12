# HTTP examples

Start the three services as described in the root README. The following examples use local loopback ports 8000/8001/8002.

## MK assay

```bash
curl -X POST http://127.0.0.1:8000/api/assays \
  -H 'Content-Type: application/json' \
  -d @examples/requests/mk_assay.json
```

Use the returned `sample_id` to query `/api/assays/<sample_id>/status` and then `/api/assays/<sample_id>`.

## HM full panel or PK-only panel

```bash
curl -X POST http://127.0.0.1:8001/api/panel \
  -H 'Content-Type: application/json' \
  -d @examples/requests/hm_panel_all.json
```

Replace the payload with `hm_panel_pk.json` to run only the dynamic-PK module. Query `/api/panel/<panel_id>/status` and `/api/panel/<panel_id>`.

## INSTR flow and droplet examples

```bash
curl -X POST http://127.0.0.1:8002/api/flow \
  -H 'Content-Type: application/json' \
  -d @examples/requests/instr_flow.json

curl 'http://127.0.0.1:8002/api/droplet/step?nozzle_depth=60&factor=2.2'
curl 'http://127.0.0.1:8002/api/droplet/ff?orifice=60&depth=60&qd=40&qc=160'
curl 'http://127.0.0.1:8002/api/chip/layoutv2'
curl 'http://127.0.0.1:8002/api/workflow'
```

Reference responses are provided under `examples/reference_outputs/`. Dynamic IDs and timestamps will differ on a new run.
