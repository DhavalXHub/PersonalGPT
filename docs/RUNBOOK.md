# Runbook

How to set up, start, update, back up, restore and remove PersonalGPT on a Windows laptop. Every
command runs in PowerShell from the project folder.

## What you need

- Windows 10 or 11 with an NVIDIA GPU (6 GB or more) and a working driver: `nvidia-smi` must print the GPU.
- [uv](https://docs.astral.sh/uv/) for Python (`winget install --id=astral-sh.uv -e`), Node.js with npm (tested with 22.19), and git.
- About 17 GB of downloads for a plain setup (8.9 GB of models and engines, plus the Python and web
  packages). Setup refuses to start with less than 40 GB free on the project drive, so that 25 GB
  stays free afterwards.

## Set up (once, online)

```powershell
git clone https://github.com/DhavalXHub/PersonalGPT.git
cd PersonalGPT
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

Setup is the only step that uses the network. It installs the Python environment (`uv sync --frozen`),
installs and builds the web interface (`npm ci`, `npm run build`), and downloads the runtime models
from the sources in `docs/LICENSES.md`, checking each file's SHA-256. Running it again skips files
that are already there and verified.

Options:

| Option | Adds | Size |
|---|---|---:|
| `-Shortlist` | the other models compared in the shortlist, and EmbeddingGemma | 21.4 GB |
| `-ForgeData` | Forge training and evaluation datasets | 9.6 GB |
| `-Tune` | style-tuning packages and the Qwen3.5 0.8B base weights | 1.8 GB |

All caches (uv, pip, npm, Hugging Face, PyTorch, CUDA, Playwright) go to `.cache\` inside the
project, set by `scripts\env.ps1`, so nothing large is written to drive C:.

## Start and stop

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
```

The app answers only at <http://127.0.0.1:8765> and opens it in your browser. `-Port 8800` picks
another port; `-NoBrowser` skips opening the browser. Ctrl+C stops the app and every model it started.

If start-up prints a warning about failing checks, `/api/health` lists them (`database`, `web`,
`disk`), and the log says more.

## Where things live

| Folder | What | In git |
|---|---|---|
| `personal\` | your database (chats, memories, notes, to-dos, settings, personas, file index), images and files sent in chats, the style adapter, logs | never |
| `personal\writing\` | your writing samples for style tuning, if you add them | never |
| `models\` | model files and engines | never |
| `runs\` | Forge training runs, evaluation outputs, the GPU lock and ledger | never |
| `.cache\` | download and build caches | never |

Folders you add in My files stay where they are; the app reads them and stores only the index.

## Logs

`personal\logs\app.jsonl` holds one JSON line per request (time, request ID, route pattern, status,
milliseconds) and per notable event (a model loaded, the GPU busy, a refused request, an error with
its type and stack frames). It never holds what you wrote or read: no message text, no search words,
no file names, no error messages. It rotates at 2 MB and keeps three old files. When the app shows
"Something went wrong", the message names the request ID to look for.

## Back up

In the app: **Privacy → Your data → Export everything** saves `personalgpt-export-<date>.zip` with
everything the app keeps. The zip is not encrypted, so keep it somewhere only you can read.

Without the app: stop it, then copy the `personal\` folder.

## Restore

In the app: **Privacy → Your data → Restore from an export**, choose the zip, and confirm. Everything
in the app is replaced by the export. The restore refuses archives that are not PersonalGPT exports,
that contain links or paths outside their folder, that expand far beyond their size, or whose
database is damaged or from a newer version; nothing changes unless every check passes.

Without the app: stop it, then put a copied `personal\` folder back in place.

## Delete everything

**Privacy → Your data → Delete everything**, then type `delete everything`. Every chat, memory,
note, to-do, setting, persona, image and file sent in chats, and the style adapter is removed, and
the database is compacted so the deleted text is not left in the file. Your own folders and
`personal\writing\` are not touched.

## Update

1. Export everything (above), or copy `personal\`.
2. Stop the app.
3. `git pull`
4. `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1` (installs the locked packages,
   rebuilds the interface and fetches any new model).
5. Start the app. Database changes are applied on start, in order, and recorded in the database
   (`PRAGMA user_version`).

## Check that it is offline

Turn Wi-Fi off (and unplug any network cable), then:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\check-offline.ps1
```

It starts the app on a throwaway data folder, uses chat, a tool, My files, "not in your files",
memory with approval, speech in and out, an image question and export, and records every connection
the app and its child processes open that leaves this computer. The result goes to
`runs\offline-check\<time>.json`; the script exits with an error if a check fails or a connection
was recorded. The file says `wifi_off: true` when no physical adapter (Wi-Fi, Ethernet) is up;
virtual adapters such as VirtualBox's or WSL's stay up and reach only this computer.

## Tune the assistant to your writing style

Put `.txt` or `.md` files you wrote in `personal\writing\` (a `# Title` line gives each file's
topic), install the tuning packages once with `scripts\setup.ps1 -Tune`, then:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\style-tune.ps1
```

It trains a small adapter, compares answers with and without it, and turns it on only if it is
closer to your style and no worse at anything else. Settings → Writing style shows the result.

## Problems

| What you see | What to do |
|---|---|
| "The GPU is busy with …, so Qwen3.5 0.8B answers on the CPU" | A training run or evaluation holds the GPU (`runs\gpu.lock`). Answers come back when it ends or pauses. |
| "… is not downloaded" | Run `scripts\setup.ps1` again. |
| "did not fit on the GPU, so it runs on the CPU" | Another program is using GPU memory. Close it and start a new conversation. |
| Start-up says the port is in use | Start with `-Port 8800`, or stop the other program. |
| "Session missing or expired" | Reload the page. Each start makes a new session. |

## Uninstall

1. Export everything first if you want to keep your data.
2. Stop the app.
3. Delete the project folder. That removes the app, its environment, the models, every cache and
   `personal\`. To keep your data, move `personal\` somewhere else first.
4. Optional, for each tool you installed only for this: `winget uninstall --id=astral-sh.uv -e`
   (uv). Developers' tools, used for checks and pushes only: `Gitleaks.Gitleaks`, `Google.OSVScanner`,
   `GitHub.cli`, and `OpenJS.NodeJS.22` and `Git.Git` if nothing else of yours uses them. Semgrep
   lives in `.cache\uv-tools`, inside the project folder.

Nothing else was installed outside the project folder. No services, scheduled tasks, registry
entries or startup items are created.
