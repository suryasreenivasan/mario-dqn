# Stops the processes started by start_training.ps1, including the real java/python
# processes their launchers spawn. Progress is saved every 50k steps.
$pids = (Get-Content "$PSScriptRoot\logs\pids.txt") -split ' '
foreach ($p in $pids) { taskkill /F /T /PID $p 2>$null | Out-Null }
Write-Output "stopped $pids"
