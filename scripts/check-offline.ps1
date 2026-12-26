# Proves PersonalGPT works with no outside connection: starts the app on a throwaway data folder,
# drives every must-have, and records any connection from the app or its child processes that leaves
# this computer. For the full proof, turn Wi-Fi off (and unplug any cable) first.
#   scripts\check-offline.ps1
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
. .\scripts\env.ps1
$ErrorActionPreference = 'Continue'
# Physical adapters only: VirtualBox, WSL and Hyper-V adapters stay up with Wi-Fi off and reach only this computer.
$up = @(Get-NetAdapter -Physical -ErrorAction SilentlyContinue | Where-Object { $_.Status -eq 'Up' })
if ($up.Count -gt 0) {
    Write-Warning ("Network adapters are up: " + (($up | ForEach-Object { $_.Name }) -join ', ') + ". The check still runs; for the full proof turn Wi-Fi off and run it again.")
}
& .\.venv\Scripts\python.exe -m scripts.offline_check @args
exit $LASTEXITCODE
