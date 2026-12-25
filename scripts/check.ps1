# Runs every check: lint, types, tests, web build and tests, repository rules, secrets, privacy and disk.
# -Online also runs the dependency audits, which need the network.
param([switch]$Online, [switch]$SkipWeb)

. "$PSScriptRoot\env.ps1"
Set-Location $script:Root
$py = Join-Path $script:Root '.venv\Scripts\python.exe'
$failed = [System.Collections.Generic.List[string]]::new()

function Step([string]$Name, [scriptblock]$Body) {
    Write-Host "== $Name" -ForegroundColor Cyan
    $global:LASTEXITCODE = 0
    try { & $Body } catch { Write-Host $_ -ForegroundColor Red; $global:LASTEXITCODE = 1 }
    if ($LASTEXITCODE -ne 0) { $failed.Add($Name) }
}

Step 'ruff lint' { & $py -m ruff check . }
Step 'ruff format' { & $py -m ruff format --check . }
Step 'pyright' { & $py -m pyright }
Step 'pytest' { & $py -m pytest }
Step 'repository rules' { & $py scripts\repo_check.py }
Step 'gitleaks (history)' { gitleaks git --redact --no-banner . }
Step 'privacy scan' { & $py scripts\privacy_scan.py }

if (-not $SkipWeb -and (Test-Path web\package.json)) {
    Push-Location web
    try {
        Step 'web lint and types' { npm.cmd run --silent check }
        Step 'web unit tests' { npm.cmd run --silent test }
        Step 'web build' { npm.cmd run --silent build }
        Step 'browser and accessibility tests' { npx.cmd playwright test }
    } finally { Pop-Location }
    Step 'design lint' { & $py scripts\design_lint.py }
}

if ($Online) {
    . "$PSScriptRoot\env.ps1" -Online
    # The locked packages, as CI audits them: the installed PyTorch is a CUDA build that PyPI does not
    # list, so auditing the environment always failed on it (round 4, row 4.17). OSV-Scanner covers it.
    $req = Join-Path $script:Root '.cache\requirements-audit.txt'
    Step 'pip-audit' {
        uv export --frozen --group tune --no-emit-project --no-hashes --format requirements.txt -o $req | Out-Null
        & $py -m pip_audit --disable-pip --no-deps -r $req --progress-spinner off
    }
    Step 'osv-scanner' { osv-scanner scan source --lockfile uv.lock --lockfile web/package-lock.json }
    if (Test-Path web\package.json) { Push-Location web; try { Step 'npm audit' { npm.cmd audit --audit-level=moderate } } finally { Pop-Location } }
}

Step 'disk' { & $py scripts\disk_report.py }

if ($failed.Count -gt 0) {
    Write-Host "FAILED: $($failed -join ', ')" -ForegroundColor Red
    exit 1
}
Write-Host 'All checks passed.' -ForegroundColor Green
