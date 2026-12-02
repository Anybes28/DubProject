$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
py -3.12 -m venv .venv-xtts
if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 is required.' }
& .\.venv-xtts\Scripts\python.exe -m pip install 'torch==2.8.0' 'torchaudio==2.8.0' --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw 'Cannot install PyTorch.' }
& .\.venv-xtts\Scripts\python.exe -m pip install 'coqui-tts==0.28.0' 'transformers<5' 'six==1.17.0'
if ($LASTEXITCODE -ne 0) { throw 'Cannot install Coqui TTS.' }
& .\.venv-xtts\Scripts\python.exe -c "from TTS.tts.models.xtts import Xtts; print('XTTS import OK')"
if ($LASTEXITCODE -ne 0) { throw 'XTTS dependency import failed.' }
# The upstream downloader displays model terms and requests acceptance in this console.
& .\.venv-xtts\Scripts\python.exe -c "from TTS.utils.manage import ModelManager; import shutil; from pathlib import Path; model, config, item = ModelManager().download_model('tts_models/multilingual/multi-dataset/xtts_v2'); source = Path(model) if Path(model).is_dir() else Path(model).parent; shutil.copytree(source, Path('models/xtts'), dirs_exist_ok=True)"
if ($LASTEXITCODE -ne 0) { throw 'XTTS model download failed or terms were declined.' }
Write-Host 'XTTS installed. Select XTTS in Dub Studio.'
