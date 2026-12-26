# Merge the current branch's pull request into main, once CI is green.
#
# main's ruleset takes changes only through a pull request with green CI, so GitHub makes the merge.
# Every merge GitHub makes carries the merging account's profile name: a squash merge as the author
# (the merge of #4), a rebase merge as the committer (#5), and with the account's commit email unless
# that is kept private (commit 2b4d78f; decision 50, docs/AUDIT.md 8.3). So the script refuses to merge
# while the profile name differs from the login, unless -ProfileNameIsFine says that name may appear in
# main. It rebases, which keeps each commit's own author. Before merging it checks the pull request's own
# commits (authors, committers, and the privacy scan of that range); after, every commit it added. The
# token cannot read the email settings (that needs the "user" scope), so a public commit email shows only
# in the check after the merge. Dependabot's commits keep Dependabot as author (round 8, audit 8.12).
# -Branch names the pull request's branch when it differs from the local one (see push.ps1).
param([string]$Remote = 'origin', [string]$Branch = '', [switch]$ProfileNameIsFine)

. "$PSScriptRoot\env.ps1" -Online
Set-Location $script:Root
$py = Join-Path $script:Root '.venv\Scripts\python.exe'
$noReply = '207077026+DhavalXHub@users.noreply.github.com'
$name = 'DhavalXHub'

# No quote marks inside the filter: Windows PowerShell 5.1 drops them when it starts a program.
$profileName = gh api user --jq '.name // empty'
if ($LASTEXITCODE -ne 0) { throw 'Could not read the GitHub profile name.' }
$profileName = "$profileName".Trim()
if ($profileName -and $profileName -ne $name -and -not $ProfileNameIsFine) {
    throw ("GitHub would write your profile name into main as this merge's committer. Change it to $name in " +
        "GitHub, Settings, Public profile, or run again with -ProfileNameIsFine.")
}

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

$expected = "$name <$noReply>"
$dependabot = 'dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>'
$authorsAllowed = @($expected, $dependabot)
$committersAllowed = @($expected, 'GitHub <noreply@github.com>')
$range = "$Remote/main..HEAD"
$ownAuthors = @(git log --format='%an <%ae>' $range | Sort-Object -Unique)
$ownCommitters = @(git log --format='%cn <%ce>' $range | Sort-Object -Unique)
$ownWrong = @($ownAuthors | Where-Object { $authorsAllowed -notcontains $_ }) +
    @($ownCommitters | Where-Object { $committersAllowed -notcontains $_ })
if ($ownAuthors.Count -eq 0 -or $ownWrong.Count -gt 0) {
    throw "The pull request's commits name someone other than $expected or Dependabot: fix them before merging."
}

Invoke-Checked gitleaks @('git', '--redact', '--no-banner', '.')
Invoke-Checked $py @('scripts\repo_check.py')
Invoke-Checked $py @('scripts\privacy_scan.py', '--range', $range)
$before = (git rev-parse "$Remote/main").Trim()
# Checked again just before the merge: a change to main since the checks above stops it here.
Invoke-Checked git @('fetch', $Remote, 'main')
if ((git rev-parse "$Remote/main").Trim() -ne $before) { throw 'main moved on during the checks: run this again.' }
Invoke-Checked gh @('pr', 'merge', "$($pr.number)", '--rebase', '--match-head-commit', $head)
Invoke-Checked git @('fetch', $Remote, 'main:main')
$authors = @(git log --format='%an <%ae>' "$before..main" | Sort-Object -Unique)
$committers = @(git log --format='%cn <%ce>' "$before..main" | Sort-Object -Unique)
if ($ProfileNameIsFine -and $profileName) { $committersAllowed += "$profileName <$noReply>" }
$wrong = @($authors | Where-Object { $authorsAllowed -notcontains $_ }) +
    @($committers | Where-Object { $committersAllowed -notcontains $_ })
if ($authors.Count -eq 0 -or $wrong.Count -gt 0) {
    throw "main's new commits name someone other than $expected. Write it under Needs you; main cannot be rewritten."
}
$merged = (git rev-parse --short main).Trim()
Write-Host "Merged pull request #$($pr.number) into main at $merged. Start the next branch from main."
