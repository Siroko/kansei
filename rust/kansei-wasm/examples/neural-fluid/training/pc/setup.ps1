# One-time setup on the PC, inside the task folder: uv, a managed Python 3.12 and a venv with
# PyTorch for CUDA 12.8 (an RTX 5090 needs a Blackwell build) and the packages the scripts use.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File setup.ps1
param([string]$Base = "C:\Users\sirok\fm\kansei-neural-fluid-example")
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $Base | Out-Null
$env:UV_INSTALL_DIR = Join-Path $Base "uv"
$env:UV_NO_MODIFY_PATH = "1"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $Base "python"
$env:UV_CACHE_DIR = Join-Path $Base "uv-cache"
$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source       # an existing uv, else one in the task folder
if (-not $uv) {
  $uv = Join-Path $env:UV_INSTALL_DIR "uv.exe"
  if (-not (Test-Path $uv)) { Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression }
}
$venv = Join-Path $Base "venv"
if (-not (Test-Path (Join-Path $venv "Scripts\python.exe"))) {
  & $uv venv --python 3.12 $venv
}
$env:VIRTUAL_ENV = $venv
& $uv pip install --index-url https://download.pytorch.org/whl/cu128 torch
& $uv pip install numpy OpenEXR pillow flip-evaluator matplotlib
& (Join-Path $venv "Scripts\python.exe") -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name() if torch.cuda.is_available() else '')"
