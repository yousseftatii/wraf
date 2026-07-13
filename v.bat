@echo off
setlocal enabledelayedexpansion

echo [INFO] Starting recursive WAV -> PNG conversion...

for /R "_external\datasets\rfs" %%f in (*.wav) do (
    set "IN=%%f"
    set "OUT=%%~dpnf.png"

    rem Convert backslashes to forward slashes
    set "IN=!IN:\=/!"
    set "OUT=!OUT:\=/!"

    echo [INFO] Converting !IN!

    python -c "import librosa, librosa.display, matplotlib.pyplot as plt, numpy as np; y,sr=librosa.load(r'!IN!', sr=None); print('[DEBUG] SR=',sr,'LEN=',len(y)); S=librosa.feature.melspectrogram(y=y,sr=sr,n_mels=256,fmax=sr//2); Sdb=librosa.power_to_db(S, ref=np.max); plt.figure(figsize=(8,8)); librosa.display.specshow(Sdb, sr=sr); plt.axis('off'); plt.savefig(r'!OUT!', dpi=300, bbox_inches='tight', pad_inches=0); plt.close(); print('[OK]', r'!OUT!')" || (
        echo [ERROR] Failed converting !IN!
        exit /b 1
    )
)

echo [INFO] Flattening PNG files into root folder...

for /R "_external\datasets\rfs" %%f in (*.png) do (
    copy /Y "%%f" "_external\datasets\rfs\" >nul
)

echo [INFO] Running preprocessing...

python _external\wavesfm\wavesfm-main\preprocessing\preprocess_rfs.py --data-path _external\datasets\rfs --output wraf_external\datasets\rfs.h5 --overwrite || (
    echo [ERROR] Preprocessing failed.
    exit /b 1
)

echo [SUCCESS] Dataset ready: wraf_external\datasets\rfs.h5
pause