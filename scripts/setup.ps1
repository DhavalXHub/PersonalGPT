# One-time setup: checks the hardware, installs the Python and web environments, downloads the
# models the budget allows and picks the ones that fit. Only this script uses the network.
#   -Dev        also installs Playwright browsers
#   -Shortlist  also downloads every shortlisted model (for re-running the model comparison)
#   -ForgeData  also downloads the Forge training and evaluation datasets
#   -Tune       also installs style-tuning packages and the base weights
param([switch]$Dev, [switch]$Shortlist, [switch]$ForgeData, [switch]$Tune)

. "$PSScriptRoot\env.ps1" -Online
Set-Location $script:Root

Write-Host '== Checking this laptop' -ForegroundColor Cyan
$gpu = & nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits
if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi failed: PersonalGPT needs an NVIDIA GPU with a working driver.' }
$dFree = (Get-PSDrive -Name (Split-Path -Qualifier $script:Root).TrimEnd(':')).Free / 1GB
Write-Host "GPU: $gpu; free space on the project drive: $([math]::Round($dFree, 1)) GB"
if ($dFree -lt 40) { throw "Setup needs about 15 GB and must leave 25 GB free; only $([math]::Round($dFree, 1)) GB is free." }

Write-Host '== Python environment' -ForegroundColor Cyan
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'uv is missing. Install it with: winget install --id=astral-sh.uv -e' }
$groups = @('sync', '--frozen')
if ($Tune) { $groups += @('--group', 'tune') }
Invoke-Checked uv $groups
$py = Join-Path $script:Root '.venv\Scripts\python.exe'

if (Test-Path web\package.json) {
    Write-Host '== Web interface' -ForegroundColor Cyan
    Push-Location web
    try {
        Invoke-Checked npm.cmd @('ci', '--no-audit')
        Invoke-Checked npm.cmd @('run', 'build')
        if ($Dev) { Invoke-Checked npx @('playwright', 'install', 'chromium', 'firefox', 'webkit') }
    } finally { Pop-Location }
}

Write-Host '== Models' -ForegroundColor Cyan
$downloads = @('--group', 'runtime')
if ($Shortlist) { $downloads += @('--group', 'shortlist') }
if ($ForgeData) { $downloads += @('--group', 'forge-data', '--group', 'eval-data') }
if ($Tune) { $downloads += @('--group', 'tune') }
Invoke-Checked $py (@('scripts\download.py') + $downloads)

if (Test-Path assistant\setup_models.py) {
    Write-Host '== Choosing models that fit this GPU' -ForegroundColor Cyan
    Invoke-Checked $py @('-m', 'assistant.setup_models')
}

Write-Host 'Setup finished. Start the app with: powershell -ExecutionPolicy Bypass -File scripts\start.ps1' -ForegroundColor Green
