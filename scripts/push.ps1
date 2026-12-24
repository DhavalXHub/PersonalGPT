# Push the current branch only after the secret, file-size and privacy checks pass.
param([string]$Remote = 'origin')

. "$PSScriptRoot\env.ps1"
Set-Location $script:Root
$py = Join-Path $script:Root '.venv\Scripts\python.exe'

Invoke-Checked gitleaks @('git', '--redact', '--no-banner', '.')
Invoke-Checked $py @('scripts\repo_check.py')
Invoke-Checked $py @('scripts\privacy_scan.py', '--unpushed')
$branch = (git rev-parse --abbrev-ref HEAD).Trim()
Invoke-Checked git @('push', '-u', $Remote, $branch)
