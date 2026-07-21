# Place the pretrained checkpoint here

WRAF fine-tunes from the WavesFM pretrained checkpoint. Put it here:

    _external/weights/wavesfm-v1p0.pth

`docker-compose.yml` mounts this directory read-only to `/weights`
(`WRAF_WEIGHTS_PATH=/weights/wavesfm-v1p0.pth`), so no configuration changes
are needed once the file is in place. Real `.pth` files are gitignored.
