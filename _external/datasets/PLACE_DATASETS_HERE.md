# Place the datasets here

WRAF never bundles datasets. Drop the preprocessed `.h5` files into the exact
locations below — these paths come straight from each task YAML's
`data.h5_path` (in `wraf/tasks/`), so nothing needs to be reconfigured.

| Task  | Task YAML            | `data.h5_path` (put the file here)      |
|-------|----------------------|-----------------------------------------|
| rml   | `wraf/tasks/rml22.yaml`  | `data/rml2022.h5`  (top-level `data/`, NOT here) |
| rfs   | `wraf/tasks/rfs.yaml`    | `_external/datasets/rfs.h5`             |
| pos5g | `wraf/tasks/pos5g.yaml`  | `_external/datasets/pos5g.h5`           |

Notes:
- **rml** is the exception: its *preprocessed* file lives in the top-level
  `data/` directory (`data/rml2022.h5`), which `docker-compose.yml` mounts to
  `/app/data`. See `data/PLACE_RML_DATA_HERE.md`.
- If you only have **raw** rml recordings, place them under
  `_external/datasets/rml22/` (mounted to `/raw_data/rml22`) and let WRAF's
  preprocessing step build `data/rml2022.h5`.
- The model weights go separately under `_external/weights/` — see the
  placeholder there.

Real `.h5` files are gitignored and will never be committed.
