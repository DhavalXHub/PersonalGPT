# Push the current branch only after the secret, file-size and privacy checks pass.
# -Branch pushes HEAD to a remote branch of another name (a new pull request) without switching.
param([string]$Remote = 'origin', [string]$Branch = '')

. "$PSScriptRoot\env.ps1"
Set-Location $script:Root
$py = Join-Path $script:Root '.venv\Scripts\python.exe'

Invoke-Checked gitleaks @('git', '--redact', '--no-banner', '.')
Invoke-Checked $py @('scripts\repo_check.py')
Invoke-Checked $py @('scripts\privacy_scan.py', '--unpushed')
$current = (git rev-parse --abbrev-ref HEAD).Trim()
if (-not $Branch -or $Branch -eq $current) {
    Invoke-Checked git @('push', '-u', $Remote, $current)
} else {
    if ($Branch -eq 'main') { throw 'Use scripts\merge.ps1 to update main.' }
    Invoke-Checked git @('push', $Remote, "HEAD:refs/heads/$Branch")
}
