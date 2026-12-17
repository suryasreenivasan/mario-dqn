# Stops the PPO trainer started by start_ppo.ps1 (and its emulator worker processes).
# It resumes from its last save (made at every test) next time.
$root = Split-Path -Parent $PSScriptRoot
$pidFile = Join-Path $root 'logs\ppo_pid.txt'
if (-not (Test-Path $pidFile)) { 'No PPO pid file'; exit }
$id = (Get-Content $pidFile).Trim()
taskkill /PID $id /T /F | Out-Null
"stopped PPO $id"
