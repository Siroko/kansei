# Start a command detached from the ssh session (Win32_Process.Create through CIM runs it outside
# the session's job object, so it survives a disconnect), log it, and record its PID to stop it.
#
#   powershell -NoProfile -File launch.ps1 -Name refs -Command "<exe> <args>"
#   powershell -NoProfile -File launch.ps1 -Stop refs
#   powershell -NoProfile -File launch.ps1 -Status refs        (running or not, and the log's tail)
param(
  [string]$Name,
  [string]$Command,
  [string]$Stop,
  [string]$Status,
  [string]$Base = "C:\Users\sirok\fm\kansei-neural-fluid-example"
)
$ErrorActionPreference = "Stop"
$logs = Join-Path $Base "logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null

if ($Stop) {
  $pidFile = Join-Path $logs "$Stop.pid"
  if (Test-Path $pidFile) {
    $p = Get-Content $pidFile
    taskkill /T /F /PID $p 2>&1 | Out-Null
    Remove-Item $pidFile
    Write-Output "stopped $Stop (pid $p)"
  } else { Write-Output "no pid file for $Stop" }
  exit 0
}
if ($Status) {
  $pidFile = Join-Path $logs "$Status.pid"
  $running = $false
  if (Test-Path $pidFile) { $running = [bool](Get-Process -Id (Get-Content $pidFile) -ErrorAction SilentlyContinue) }
  Write-Output "$Status running: $running"
  $log = Join-Path $logs "$Status.log"
  if (Test-Path $log) { Get-Content $log -Tail 15 }
  exit 0
}

$out = Join-Path $logs "$Name.log"
$cmd = "cmd.exe /c `"$Command > `"$out`" 2>&1`""
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = $Base }
if ($r.ReturnValue -ne 0) { throw "Win32_Process.Create failed: $($r.ReturnValue)" }
Set-Content -Path (Join-Path $logs "$Name.pid") -Value $r.ProcessId
Write-Output "started $Name (pid $($r.ProcessId)), log $out"
