# Merge the current branch's pull request into main, once CI is green.
#
# main's ruleset takes changes only through a pull request with green CI, so the merge is a squash
# merge made by GitHub. GitHub writes a merge under the account's commit email unless told otherwise:
# that is how one early commit carried a personal address, removed before the repository went public
# (decision 50). The merge therefore names the no-reply address itself, and the result is checked.
# -Branch names the pull request's branch when it differs from the local one (see push.ps1).
param([string]$Remote = 'origin', [string]$Branch = '')

. "$PSScriptRoot\env.ps1" -Online
Set-Location $script:Root
$py = Join-Path $script:Root '.venv\Scripts\python.exe'
$noReply = '207077026+DhavalXHub@users.noreply.github.com'

$branch = if ($Branch) { $Branch } else { (git rev-parse --abbrev-ref HEAD).Trim() }
if ($branch -eq 'main') { throw 'Run this from the pull request branch, not main.' }
$pr = gh pr view $branch --json 'number,state,headRefOid' | ConvertFrom-Json
if ($pr.state -ne 'OPEN') { throw "No open pull request for $branch." }
$head = (git rev-parse HEAD).Trim()
if ($pr.headRefOid -ne $head) { throw 'The pull request head differs from local HEAD: push first.' }

$checks = gh pr checks $branch --json 'name,bucket' | ConvertFrom-Json
$notPassed = @($checks | Where-Object { $_.bucket -ne 'pass' -and $_.bucket -ne 'skipping' })
if ($checks.Count -eq 0 -or $notPassed.Count -gt 0) {
    throw "CI is not green: $(($notPassed | ForEach-Object { "$($_.name)=$($_.bucket)" }) -join ', ')"
}

Invoke-Checked git @('fetch', $Remote, 'main')
git merge-base --is-ancestor "$Remote/main" HEAD
if ($LASTEXITCODE -ne 0) { throw 'main has moved on: rebase this branch on it, push, and wait for CI again.' }

Invoke-Checked gitleaks @('git', '--redact', '--no-banner', '.')
Invoke-Checked $py @('scripts\repo_check.py')
Invoke-Checked $py @('scripts\privacy_scan.py', '--unpushed')
Invoke-Checked gh @('pr', 'merge', "$($pr.number)", '--squash', '--author-email', $noReply, '--match-head-commit', $head)
Invoke-Checked git @('fetch', $Remote, 'main:main')
$author = (git log -1 --format='%ae' main).Trim()
if ($author -ne $noReply) {
    throw "main's new commit names $author as its author, not the no-reply address. Write it under Needs you."
}
$merged = (git rev-parse --short main).Trim()
Write-Host "Merged pull request #$($pr.number) into main at $merged. Start the next branch from main."
