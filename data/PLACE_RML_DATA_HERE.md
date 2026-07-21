# Preprocessed rml dataset location

The `rml` task reads its preprocessed dataset from this directory:

    data/rml2022.h5

This path is `data.h5_path` in `wraf/tasks/rml22.yaml`. `docker-compose.yml`
mounts this directory to `/app/data`. Drop `rml2022.h5` here (or let WRAF's
preprocessing step generate it from raw recordings under
`_external/datasets/rml22/`). Real `.h5` files are gitignored.
