# Start Cycles reference renders of a dump detached, one Blender per shard (several share the GPU
# better than one), each restartable (it skips frames already written).
#
#   powershell -NoProfile -File refs.ps1 -Data data\train -Out data\train_refs -Shards 4 [-Extra "--position"]
param(
  [string]$Data,
  [string]$Out,
  [int]$Shards = 4,
  [string]$Extra = "",
  [string]$Name = "refs",
  [string]$Base = "C:\Users\sirok\fm\kansei-neural-fluid-example",
  [string]$Blender = "C:\Users\sirok\blender\blender-5.1.0-windows-x64\blender.exe"
)
$script = Join-Path $Base "code\rust\kansei-wasm\examples\neural-fluid\training\blender\render_refs.py"
$launch = Join-Path $Base "code\rust\kansei-wasm\examples\neural-fluid\training\pc\launch.ps1"
for ($k = 0; $k -lt $Shards; $k++) {
  $cmd = "`"$Blender`" -b --factory-startup -P `"$script`" -- --data `"$Base\$Data`" --out `"$Base\$Out`" --shard $k --shards $Shards $Extra"
  & $launch -Name "$Name$k" -Command $cmd
}
