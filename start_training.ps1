# Starts the emulator bridge and the trainer as background processes that keep
# running after you close this window. Logs: logs\bridge.log, logs\train.log
# Usage:  powershell -ExecutionPolicy Bypass -File start_training.ps1 [all|1-1] [budget]
param([string]$Level = "all", [string]$Budget = "3000000")
$root = $PSScriptRoot
New-Item -ItemType Directory -Force "$root\logs" | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
foreach ($f in "train", "bridge") {
    if (Test-Path "$root\logs\$f.log") { Move-Item "$root\logs\$f.log" "$root\logs\$f-$stamp.log" }
}
$bridge = Start-Process -FilePath "$root\gym_bridge\venv\Scripts\python.exe" -ArgumentList "-u", "server.py" `
    -WorkingDirectory "$root\gym_bridge" -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput "$root\logs\bridge.log" -RedirectStandardError "$root\logs\bridge.err.log"
$trainer = Start-Process -FilePath "java" -ArgumentList "@target/train-args.txt", $Level, $Budget `
    -WorkingDirectory $root -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput "$root\logs\train.log" -RedirectStandardError "$root\logs\train.err.log"
"$($bridge.Id) $($trainer.Id)" | Set-Content "$root\logs\pids.txt"
Write-Output "bridge pid $($bridge.Id), trainer pid $($trainer.Id)"
