# Start PersonalGPT (offline) and open it in the browser. Ctrl+C stops it and every model it started.
param([switch]$NoBrowser, [int]$Port = 8765)

. "$PSScriptRoot\env.ps1"
Set-Location $script:Root
$py = Join-Path $script:Root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { throw 'The Python environment is missing. Run scripts\setup.ps1 first.' }
if (-not (Test-Path web\dist\index.html)) { throw 'The interface is not built. Run scripts\setup.ps1 first.' }

$env:PERSONALGPT_PORT = "$Port"
$server = Start-Process -FilePath $py -ArgumentList @('-m', 'assistant') -PassThru -NoNewWindow
$url = "http://127.0.0.1:$Port"
$ready = $false
foreach ($i in 1..120) {
    if ($server.HasExited) { throw "PersonalGPT stopped during start-up (exit code $($server.ExitCode)). See the messages above." }
    try {
        $health = Invoke-RestMethod -Uri "$url/api/health" -TimeoutSec 2
        if ($null -ne $health.ok) { $ready = $true; break }
    } catch { Start-Sleep -Milliseconds 500 }
}
if (-not $ready) { Stop-Process -Id $server.Id -Force; throw 'PersonalGPT did not answer within 60 seconds.' }
if (-not $health.ok) {
    $failing = ($health.checks.PSObject.Properties | Where-Object { -not $_.Value } | ForEach-Object { $_.Name }) -join ', '
    Write-Warning "PersonalGPT started, but these checks fail: $failing. See personal\logs\app.jsonl."
}
Write-Host "PersonalGPT is running at $url (press Ctrl+C to stop)." -ForegroundColor Green
if (-not $NoBrowser) { Start-Process $url }
try { Wait-Process -Id $server.Id } finally { if (-not $server.HasExited) { Stop-Process -Id $server.Id } }
