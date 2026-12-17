# Starts the PPO trainer in the background on this PC.
# Usage (from the project root):  powershell -ExecutionPolicy Bypass -File ppo\start_ppo.ps1 [envs]
# Log: logs\ppo.log. Stop: powershell -ExecutionPolicy Bypass -File ppo\stop_ppo.ps1
# Progress is saved at every test (every 20 updates), and it resumes from there.
param([int]$Envs = 6)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
New-Item -ItemType Directory -Force logs | Out-Null
$py = Join-Path $root 'gym_bridge\venv\Scripts\python.exe'
$p = Start-Process -FilePath $py -ArgumentList '-u', 'ppo\train_ppo.py', '--envs', $Envs, '--threads', '2' `
    -RedirectStandardOutput logs\ppo.log -RedirectStandardError logs\ppo.err.log -WindowStyle Hidden -PassThru
$p.Id | Out-File -Encoding ascii logs\ppo_pid.txt
"PPO trainer pid $($p.Id), $Envs games. Log: logs\ppo.log"
