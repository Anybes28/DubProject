param([string]$TorchPython = '')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
if ($TorchPython) {
    & $TorchPython -c "import torch, torchaudio"
    if ($LASTEXITCODE -ne 0) { throw 'Select Python containing working torch and torchaudio.' }
    & $TorchPython -m venv --system-site-packages .venv-voice-lab
} else {
    py -3.12 -m venv .venv-voice-lab
}
if ($LASTEXITCODE -ne 0) { throw 'Cannot create voice analysis environment.' }
$labPython = Join-Path (Get-Location) '.venv-voice-lab/Scripts/python.exe'
if (-not $TorchPython) {
    & $labPython -m pip install 'torch==2.8.0' 'torchaudio==2.8.0' --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed.' }
}
& $labPython -m pip install -r requirements-voice-lab.txt
if ($LASTEXITCODE -ne 0) { throw 'Voice analysis dependencies failed.' }
& $labPython scripts/install_voice_lab.py
if ($LASTEXITCODE -ne 0) { throw 'Model download failed. Re-running resumes installation.' }
Write-Host 'Voice laboratory installed. Run start_voice_lab.bat.'
