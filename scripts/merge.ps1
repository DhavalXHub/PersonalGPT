# Merge the current branch's pull request by fast-forwarding main to it, once CI is green.
#
# GitHub's web merges (squash, rebase, merge commit) write commits under the account's own name and
# email; a fast-forward keeps the no-reply identity of every commit. Nothing is rewritten and nothing
# is forced: git refuses the push unless main is an ancestor of this branch.
# -Branch names the pull request's branch when it differs from the local one (see push.ps1).
param([string]$Remote = 'origin', [string]$Branch = '')

. "$PSScriptRoot\env.ps1" -Online
Set-Location $script:Root
$py = Join-Path $script:Root '.venv\Scripts\python.exe'

$branch = if ($Branch) { $Branch } else { (git rev-parse --abbrev-ref HEAD).Trim() }
if ($branch -eq 'main') { throw 'Run this from the pull request branch, not main.' }
$pr = gh pr view $branch --json 'number,state,headRefOid' | ConvertFrom-Json
if ($pr.state -ne 'OPEN') { throw "No open pull request for $branch." }
$head = (git rev-parse HEAD).Trim()
if ($pr.headRefOid -ne $head) { throw 'The pull request head differs from local HEAD: push first.' }

$checks = gh pr checks $branch --json 'name,bucket' | ConvertFrom-Json
$notPassed = @($checks | Where-Object { $_.bucket -ne 'pass' })
if ($checks.Count -eq 0 -or $notPassed.Count -gt 0) {
    throw "CI is not green: $(($notPassed | ForEach-Object { "$($_.name)=$($_.bucket)" }) -join ', ')"
}

Invoke-Checked git @('fetch', $Remote, 'main')
git merge-base --is-ancestor "$Remote/main" HEAD
if ($LASTEXITCODE -ne 0) { throw 'main has moved on: rebase this branch on it, push, and wait for CI again.' }

Invoke-Checked gitleaks @('git', '--redact', '--no-banner', '.')
Invoke-Checked $py @('scripts\repo_check.py')
Invoke-Checked $py @('scripts\privacy_scan.py', '--unpushed')
Invoke-Checked git @('push', $Remote, "HEAD:main")
Invoke-Checked git @('fetch', $Remote, 'main:main')
Write-Host "Merged pull request #$($pr.number) into main at $head."
