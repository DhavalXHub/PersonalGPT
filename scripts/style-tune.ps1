# Teach a model your writing style, offline (master prompt section 6, item 9).
#
#   scripts\style-tune.ps1                       # your writing in personal\writing -> personal\style
#   scripts\style-tune.ps1 -Samples datasets\style\invented -Out runs\style\invented   # the invented proof
#
# Put .txt or .md files of your own writing in personal\writing first. Most files are learned from and
# the rest are held back to test on. The adapter is turned on only if answers come out closer to your
# style and no worse at tool calls, instructions, arithmetic or Hindi and Gujarati. It needs the GPU:
# a running Forge training job pauses for it and carries on afterwards.
param(
    [string]$Samples = 'personal\writing',
    [string]$Out = 'personal\style',
    [string]$Model = 'qwen3.5-0.8b',
    [int]$Epochs = 3
)

. "$PSScriptRoot\env.ps1"
Set-Location $script:Root
$py = Join-Path $script:Root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { throw 'The Python environment is missing. Run scripts\setup.ps1 first.' }
if (-not (Test-Path $Samples)) { throw "There is no $Samples folder. Put your .txt or .md files there first." }
& $py -c 'import peft, bitsandbytes' 2>$null
if ($LASTEXITCODE -ne 0) { throw 'The tuning packages are missing. Run: uv sync --group tune --inexact (needs the network once).' }

Invoke-Checked $py @('-m', 'assistant.style_train', '--samples', $Samples, '--out', $Out, '--model', $Model, '--epochs', "$Epochs")
$table = Join-Path $Out 'table.md'
if (Test-Path $table) { Get-Content $table }
