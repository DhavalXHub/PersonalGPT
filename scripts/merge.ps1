# Merge the current branch's pull request into main, once CI is green.
#
# main's ruleset takes changes only through a pull request with green CI, so GitHub makes the merge.
# A squash merge writes a new commit under the account's profile name (and, unless told otherwise, its
# commit email): that is how commit 2b4d78f carried a personal address, and how the merge of #4 carried
# the profile name (decision 50, docs/AUDIT.md 8.3). A rebase merge keeps each commit's own author, so
# the script rebases, then checks the name and address of every commit it added to main.
# -Branch names the pull request's branch when it differs from the local one (see push.ps1).
param([string]$Remote = 'origin', [string]$Branch = '')

. "$PSScriptRoot\env.ps1" -Online
Set-Location $script:Root
$py = Join-Path $script:Root '.venv\Scripts\python.exe'
$noReply = '207077026+DhavalXHub@users.noreply.github.com'
$name = 'DhavalXHub'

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
$before = (git rev-parse "$Remote/main").Trim()
Invoke-Checked gh @('pr', 'merge', "$($pr.number)", '--rebase', '--match-head-commit', $head)
Invoke-Checked git @('fetch', $Remote, 'main:main')
$authors = @(git log --format='%an <%ae>' "$before..main" | Sort-Object -Unique)
$expected = "$name <$noReply>"
$others = @($authors | Where-Object { $_ -ne $expected })
if ($authors.Count -eq 0 -or $others.Count -gt 0) {
    throw "main's new commits are not all by $expected. Write it under Needs you; main cannot be rewritten."
}
$merged = (git rev-parse --short main).Trim()
Write-Host "Merged pull request #$($pr.number) into main at $merged. Start the next branch from main."
