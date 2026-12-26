# Run every evaluation again, offline, from the saved models, then rewrite the results part of
# docs/EVALUATION.md from the files they write.
#
#   scripts\eval.ps1                          # everything (GPU, a few hours)
#   scripts\eval.ps1 -Only files,hidden       # some groups: models, runtime, files, hidden, memory,
#                                             # speech, images, style, forge, vram, interface
#   scripts\eval.ps1 -Limit 10                # a quick smoke run: the first 10 items of each test
#   scripts\eval.ps1 -Shortlist               # also the models compared in the shortlist (setup.ps1 -Shortlist first)
#
# Each step asks Forge training to pause through the GPU lock and resumes it afterwards. A failed step
# is reported and the others still run; the script exits 1 if any failed.
param(
    [string[]]$Only = @(),
    [int]$Limit = 0,
    [switch]$Shortlist
)

Set-Location (Split-Path $PSScriptRoot -Parent)
. .\scripts\env.ps1
$ErrorActionPreference = 'Continue'
$py = '.\.venv\Scripts\python.exe'
$model = 'qwen3.5-4b'
$embed = 'qwen3-embedding-0.6b'
$lim = if ($Limit -gt 0) { @('--limit', "$Limit") } else { @() }
$failed = @()

function Step([string]$Name, [string[]]$Arguments) {
    if ($Only.Count -gt 0 -and $Only -notcontains $Name.Split('-')[0]) { return }
    $start = Get-Date
    Write-Host "== $Name" -ForegroundColor Cyan
    & $py @Arguments
    $code = $LASTEXITCODE
    $mins = [math]::Round(((Get-Date) - $start).TotalMinutes, 1)
    if ($code -ne 0) {
        Write-Host "   $Name failed (exit $code) after $mins min" -ForegroundColor Red
        $script:failed += $Name
    } else {
        Write-Host "   $Name done in $mins min"
    }
}

function GpuStep([string]$Name, [string[]]$Arguments) {
    Step $Name (@('-m', 'evals.gpu_job', $Name, '--') + $Arguments)
}

# Assistant models: instructions, maths, tool calls, languages and speed (holds the GPU itself). The four
# quality tests run again even when a saved result exists; the first result is kept beside the new one.
$models = if ($Shortlist) { 'qwen3.5-4b,gemma-4-e4b,granite-4.2-3b,ministral-3-3b,gpt-oss-20b' } else { $model }
Step 'models' (@('-m', 'evals.shortlist', '--models', $models, '--rerun', 'tools,languages,ifeval,gsm8k') + $lim)
Step 'runtime-settings' @('-m', 'evals.runtime', 'settings')
Step 'runtime-app' @('-m', 'evals.runtime', 'app')

# My files: retrieval settings, answers with sources, search speed at 50,000 passages.
GpuStep 'files-retrieval' (@('evals.files_eval', 'retrieval', '--embed', $embed) + $lim)
GpuStep 'files-threshold' (@('evals.files_eval', 'threshold', '--model', $model) + $lim)
GpuStep 'files-answers' (@('evals.files_eval', 'answers', '--model', $model, '--split', 'test') + $lim)
GpuStep 'files-scale' @('evals.search_scale', '--pieces', '50000', '--queries', '100')

# Interface: Lighthouse on every main screen (no GPU; needs web\dist, from npm run build).
if ($Only.Count -eq 0 -or $Only -contains 'interface') {
    Write-Host '== interface' -ForegroundColor Cyan
    Push-Location web
    node scripts/lighthouse.mjs
    if ($LASTEXITCODE -ne 0) { $failed += 'interface' }
    Pop-Location
}

# GPU memory of each model and each mode (decision 36).
GpuStep 'vram' @('evals.vram')

# Safety: hidden instructions and memory.
GpuStep 'hidden' (@('evals.hidden_eval', '--model', $model, '--split', 'test') + $lim)
GpuStep 'memory' (@('evals.memory_eval', '--model', $model) + $lim)

# Voice and images.
Step 'speech-stt-gpu' @('-m', 'evals.speech_eval', 'stt', '--model', 'whisper-large-v3-turbo', '--device', 'gpu')
Step 'speech-stt-cpu' @('-m', 'evals.speech_eval', 'stt', '--model', 'whisper-small', '--device', 'cpu')
GpuStep 'speech-latency' @('evals.speech_eval', 'latency', '--model', $model)
GpuStep 'images' @('evals.image_eval', '--model', $model)

# Style tuning: the saved adapter from the invented-writer proof, scored again (holds the GPU itself).
if (Test-Path 'runs\style\invented\result.json') {
    Step 'style' (@('-m', 'evals.style_eval', '--run', 'runs\style\invented') + $lim)
} elseif ($Only.Count -eq 0 -or $Only -contains 'style') {
    Write-Host '== style: no saved run; train it with scripts\style-tune.ps1 -Samples datasets\style\invented -Out runs\style\invented' -ForegroundColor Yellow
}

# Forge: the run table, the ablation table, the scaling fit, HellaSwag on the F5 base model, and the
# local judge's comparison of the F6 chat model with it.
Step 'forge-report' @('-m', 'forge.report', 'runs')
Step 'forge-ablations' @('-m', 'forge.ablations', 'table')
if (Test-Path 'runs\f4-*\summary.json') { Step 'forge-scaling' @('-m', 'forge.scaling', 'fit') }
if (Test-Path 'runs\f5-fineweb-edu\ckpt\best.pt') {
    Step 'forge-hellaswag' (@('-m', 'forge.hellaswag', '--run', 'runs\f5-fineweb-edu', '--best') + $lim)
}
if (Test-Path 'runs\f6-chat\ckpt\best.pt') { GpuStep 'f6-judge' @('evals.f6_judge', '--n', '100') }

& $py -m evals.report
if ($failed.Count -gt 0) {
    Write-Host "Failed: $($failed -join ', ')" -ForegroundColor Red
    exit 1
}
Write-Host 'Every evaluation ran. Results: docs\EVALUATION.md'
