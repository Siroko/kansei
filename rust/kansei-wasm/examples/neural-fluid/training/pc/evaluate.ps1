# A trained run scored on the held-out sequence: its weights exported, the engine's network run on
# every sequence frame (native --eval: the whole runtime path), PyTorch's and the engine's
# predictions scored against Cycles, and comparison images.
#
#   powershell -NoProfile -File evaluate.ps1 -Run pilot [-Checkpoint best.pt] [-Images s0005,s0020,s0035,s0050] [-Sponza <dir>]
param(
  [string]$Run,
  [string]$Checkpoint = "best.pt",
  [string]$Images = "s0005,s0020,s0035,s0050",
  [string]$Base = "C:\Users\sirok\fm\kansei-neural-fluid-example",
  [string]$Sponza = "C:\Users\sirok\fm\kansei-neural-fluid-example\assets\gltf-sample-assets\Models\Sponza\glTF"
)
# (native.exe logs on stderr, which "Stop" would take for a failure)
$ErrorActionPreference = "Continue"
$py = Join-Path $Base "venv\Scripts\python.exe"
$t = Join-Path $Base "code\rust\kansei-wasm\examples\neural-fluid\training"
$out = Join-Path $Base "eval\$Run"
New-Item -ItemType Directory -Force -Path $out | Out-Null
& $py "$t\export.py" --run "$Base\runs\$Run" --checkpoint $Checkpoint --out "$out\neural_fluid.nfw"
if ($LASTEXITCODE -ne 0) { throw "export failed" }
cmd /c "`"$Base\target\release\native.exe`" --eval `"$Base\data\seq`" --weights `"$out\neural_fluid.nfw`" --out `"$out\wgsl`" --sponza `"$Sponza`" 2>&1"
if ($LASTEXITCODE -ne 0) { throw "native --eval failed" }
& $py "$t\evaluate.py" --data "$Base\data\seq" --refs "$Base\data\seq_refs" --out "$out\metrics" --run "$Base\runs\$Run" --checkpoint $Checkpoint --wgsl "$out\wgsl" --images $Images
& $py "$t\figures.py" --data "$Base\data\seq" --refs "$Base\data\seq_refs" --wgsl "$out\wgsl" --out "$out\figures" --names $Images --flip --strip $Images
