param([string]$TorchPython = 'F:/Programs/ComfyUI/python/python.exe')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path -LiteralPath $TorchPython -PathType Leaf)) { throw 'Select Python with installed torch/torchaudio using -TorchPython.' }
& $TorchPython -c "import torch, torchaudio; print('Using PyTorch:', torch.__version__, 'GPU:', torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) { throw 'The selected Python must contain working torch and torchaudio.' }
& $TorchPython -m venv --system-site-packages .venv-cosyvoice
if ($LASTEXITCODE -ne 0) { throw 'Cannot create CosyVoice environment.' }
if (-not (Test-Path -LiteralPath 'vendor/CosyVoice/.git')) {
    git clone https://github.com/FunAudioLLM/CosyVoice.git vendor/CosyVoice
    if ($LASTEXITCODE -ne 0) { throw 'CosyVoice source download failed.' }
}
git -C vendor/CosyVoice checkout 074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc
if ($LASTEXITCODE -ne 0) { throw 'Cannot select validated CosyVoice revision.' }
git -C vendor/CosyVoice submodule update --init --recursive
if ($LASTEXITCODE -ne 0) { throw 'Matcha-TTS download failed.' }
& .\.venv-cosyvoice\Scripts\python.exe -m pip install 'setuptools<81' wheel
if ($LASTEXITCODE -ne 0) { throw 'Build prerequisites failed.' }
& .\.venv-cosyvoice\Scripts\python.exe -m pip install --no-build-isolation -r requirements-cosyvoice.txt
if ($LASTEXITCODE -ne 0) { throw 'CosyVoice dependencies failed.' }
& .\.venv-cosyvoice\Scripts\python.exe -c "import os; os.environ['HF_HUB_DISABLE_XET']='1'; from huggingface_hub import snapshot_download; snapshot_download('FunAudioLLM/Fun-CosyVoice3-0.5B-2512', revision='29e01c4e8d000f4bcd70751be16fa94bf3d85a18', local_dir='models/cosyvoice3', allow_patterns=['CosyVoice-BlankEN/*','campplus.onnx','cosyvoice3.yaml','flow.pt','hift.pt','llm.pt','speech_tokenizer_v3.onnx','README.md','config.json','configuration.json'], max_workers=3)"
if ($LASTEXITCODE -ne 0) { throw 'CosyVoice model download failed. Re-running resumes it.' }
Write-Host 'CosyVoice 3 installed. Restart Dub Studio and select CosyVoice 3.'
