# Place the WavesFM repository here

WRAF runs experiments *against* the WavesFM foundation-model repo — it is a
separate codebase that is **not** bundled here. Copy or clone your existing
WavesFM repo so that its **contents** land directly in this directory
(`_external/wavesfm/wavesfm-main/`), not nested one level deeper.

After you do this, the following path must resolve:

    _external/wavesfm/wavesfm-main/main_finetune.py

`docker-compose.yml` mounts this directory to `/repo` inside the container
(`WRAF_REPO_PATH=/repo`), so no configuration changes are needed once the
files are in place.
