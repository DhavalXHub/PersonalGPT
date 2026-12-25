# Design

Impeccable's method (pbakaus/impeccable), applied by hand per decision 1: product context first,
then a short brief, then three directions and a choice. Critique rounds and screenshots are logged
at the end of this file.

## Product context

- **Platform:** a desktop web app served from `127.0.0.1` and opened in the browser of one laptop.
  Widths from 768 px (a half-screen window) to 1920 px.
- **User:** one person, on their own machine, asking about their own files and notes. They are
  technical enough to run a PowerShell script and curious about how the model works (Forge).
- **Purpose:** answers they can check. The product's one promise is that nothing leaves the laptop
  and that every claim about their files points at the passage it came from.
- **Operating context:** day and evening use at a desk, often beside an editor or a document. Long
  sessions; reading matters more than glancing.
- **Constraints:** offline (no web fonts, no CDNs); strict CSP (no inline scripts or styles in
  markup); a small CPU model may answer slowly while training runs; GPU state changes underneath.
- **Principles:** evidence next to the claim; say what is happening (which model, which device,
  what was summarised); one main action per screen; plain words.

## Brief

1. **Job:** ask a question, get an answer, check it against the source in one glance.
2. **Proof of success:** from a cited sentence to the exact passage in under a second, with no
   scrolling and no new tab; and back again.
3. **Scope:** Ask (chat and files), Files, Memory, Forge studio, Evaluation, Privacy, Resources
   (inside a status popover and the Privacy page), Settings. A command palette and `?` shortcuts.
4. **States:** first run, model loading, model missing, GPU busy with training, out of memory,
   indexing, file unreadable, nothing found, empty, slow answer, server stopped.
5. **Layout intent:** reading first. Chrome recedes; the answer and its evidence carry the page.

## Three directions

### A. Margin

Answers are set like a well-made page. Each sentence that rests on a source carries a small
numbered marker; the passage itself sits in the right margin at the height of its sentence, like a
sidenote. Focusing or hovering either one tints both with the accent wash and outlines the note.
Activating a note opens the whole file at that passage in a side sheet. The conversation list is
a quiet left column; the composer is a plain field under the thread.

- Type: IBM Plex Sans for everything readable, IBM Plex Mono for code only.
- Colour: warm paper neutrals, ink text, one ochre accent that reads as a highlighter.
- When the conversation area is narrower than 59rem (a container query, so it follows the space
  actually left beside the lists, not the window width), the margin folds away and a marker opens
  its passage in the side sheet.
- Risk: margin notes need careful collision handling when several sentences cite sources.

### B. Workbench

Three fixed panes: conversations, thread, and an evidence pane that always shows the full source
document scrolled to the passage. Dense, keyboard-first, tabbed like an IDE. Every number is
visible: tokens, latency, scores.

- Type: one grotesque at 14 px, tight leading. Colour: cool graphite, a blue accent.
- Strength: power users and the 5,000-document folder.
- Risk: it reads as a developer tool and buries the answer under instrumentation; the evidence
  pane is empty for half of all questions (general chat), wasting a third of the screen.

### C. Ledger

One centred column and nothing else on screen. Answers arrive as entries in a running log with
dates and model names in the gutter; sources are footnotes at the end of each entry; everything
else (files, memory, Forge) is reached through the command palette.

- Type: a serif for answers, a sans for labels. Colour: near-monochrome.
- Strength: the calmest option, and very fast to build.
- Risk: footnotes at the end break the sentence-to-passage link (the eye travels away and back),
  and hiding navigation in a palette fails the first-time user.

### Choice: A, Margin

The signature detail of the product is the link between a sentence and its passage. Margin makes
that link spatial: the passage sits beside the claim, so checking costs a sideways glance, not a
click. Workbench shows the evidence but separates it from the sentence; Ledger pushes it to the
end. Margin also suits the reading-heavy use, keeps general chat uncluttered (no empty pane), and
folds cleanly to 768 px, where markers open the passage in the side sheet. From Workbench it keeps the side sheet that
opens the full file at the passage, and the visible model and device line under each answer.

## System

### Type

- **Families:** IBM Plex Sans (400, 500, 600) and IBM Plex Mono (400) for code blocks and inline
  code. Both SIL OFL 1.1, bundled from `@fontsource`. Numbers use `font-variant-numeric:
  tabular-nums` wherever they line up (tables, Forge panels, resource figures).
- **Scale** (rem, 16 px base, ratio about 1.2): 0.8125 caption · 0.875 small/UI · 1 body ·
  1.0625 answer · 1.25 h3 · 1.5 h2 · 1.875 h1. Answer text 17 px / 1.65 in a 35rem lane, about
  70 characters a line (measured in round 3 of the critique).
- Headings use `text-wrap: balance`; prose uses `pretty`. Tracking never below -0.02em.

### Colour (OKLCH)

| Token | Light | Dark | Use |
|---|---|---|---|
| `paper` | 0.985 0.004 85 | 0.19 0.006 80 | Page |
| `surface` | 0.97 0.006 85 | 0.225 0.007 80 | Columns, composer |
| `line` | 0.90 0.008 85 | 0.32 0.008 80 | Rules and borders |
| `muted` | 0.50 0.012 80 | 0.72 0.012 85 | Secondary text (≥ 4.5:1) |
| `ink` | 0.23 0.01 80 | 0.94 0.006 85 | Text, primary buttons |
| `accent` | 0.52 0.12 70 | 0.80 0.12 85 | Markers, links, focus ring |
| `accent-wash` | 0.94 0.06 90 | 0.33 0.06 80 | The sentence and passage highlight |
| `danger` | 0.50 0.17 28 | 0.72 0.15 28 | Errors and delete actions only |
| `scrim` | 0.20 0.01 80 / 30% | 0 0 0 / 55% | Behind dialogs and sheets; always darkens |

Neutrals are tinted towards the accent's hue so the page reads as paper, not grey. Status always
pairs an icon and a word with any colour.

### Charts (Forge studio)

- One measure per chart and one y-axis; two measures are two charts. Lines 2 px, a recessive grid,
  tick labels in `muted`, values and labels always in text colours, never the series colour.
- Series colours are four categorical slots used in fixed order (`--series-1` to `--series-4`): blue,
  orange, aqua, yellow, with dark-theme steps of the same hues. A run keeps its slot while other
  runs are added to or removed from a comparison. Checked with the dataviz palette validator against
  this app's own surfaces: light on `paper` (#fbfaf7) passes lightness, chroma, colour-blind
  separation (worst adjacent ΔE 11.8) and normal-vision separation (23.8), and warns that orange,
  aqua and yellow are under 3:1 against the page, so every chart has visible axis labels, a legend
  and end labels when it shows several runs, and a table view. Dark on `paper` (#151411) passes all
  checks, contrast included.
- Hover, or focus and the arrow keys, shows a crosshair and every run's value at that step.
- The attention and logit-lens grids use one hue (series 1) mixed into the surface in OKLab, so a
  darker cell means more weight. OKLCH mixing was tried first and drifted through green.

### Space, shape, motion

- 4 px base: 4, 8, 12, 16, 24, 32, 48, 64. Groups tight, separation generous; more space above a
  heading than below.
- Radius 6 px on controls, 10 px on sheets. One-pixel borders; no shadows except under sheets and
  menus.
- Motion 120–180 ms, exponential ease-out, only to explain a change (a sheet sliding in, a passage
  expanding). `prefers-reduced-motion` turns it off.
- Light or dark follows the system setting, with a manual switch; both are designed, neither is a
  filter of the other.

### Icons

Lucide, one stroke width (1.75), 16 or 20 px, always with a text label or an accessible name.

### Banned (section 11) and how it is enforced

No gradients, glow, glass, gradient text, emoji or sparkle icons, mascots, nested cards, badges on
everything, fake progress or typing delays, hype words, invented social proof, eyebrows above
headings, a coloured bar down one side of a box, monospace as decoration. `scripts\design_lint.py`
checks the built CSS and the source for gradients, `backdrop-filter`, banned words and emoji.

## Screens and states

| Screen | Main action | States designed |
|---|---|---|
| Ask | Send a question | first run, model loading, model missing, GPU busy (CPU model notice), out of memory (fallback notice), slow answer (elapsed time, stop), summarised, server stopped, empty conversation |
| Files | Add a folder | empty, indexing with counts, file unreadable (reason and path), nothing found |
| Memory | Review suggestions | empty, pending suggestion, edited, deleted with undo |
| Forge studio | Start or resume a run | no runs, GPU busy, running, paused by guard (reason), finished |
| Evaluation | Read the latest results | no results yet (the command to run), stale results (date) |
| Privacy | Export everything | measured network status, delete everything (typed confirmation) |
| Settings | Change a setting | saved |

### Layout

Everything in a conversation shares one lane (`--lane`, 35rem): the question, the answer, notices,
approval cards, the empty state and the composer, so the eye never changes axis. The source margin
(`--margin`, 18rem) sits to the right of the lane, so a conversation without sources sits left of
centre on very wide screens; that is deliberate, the margin stays where the notes will appear. The
rail is 80 px with a caption under each icon. The conversation list sits beside the thread from
1024 px and opens over it, with a scrim, below that.

## Critique log

Screenshots come from `web/e2e/screens.spec.ts` (`SCREENS=<round> npx playwright test
e2e/screens.spec.ts`): five screens (empty, answer, approval, palette, settings) at 768, 1280,
1440 and 1920 px in light and dark, against the mock engine and invented data. They are written
to `.cache/screens/<round>/`, outside git. Scores use Nielsen's ten heuristics, 0 (absent) to 4
(no problem found), as Impeccable's critique step does; only heuristics that moved are listed
after round 1.

### Round 1 (2026-12-25)

| Heuristic | Score | Evidence |
|---|---|---|
| Visibility of system status | 3 | Model and device under each answer; elapsed time while waiting; no stats from the mock |
| Match with the real world | 4 | Plain words throughout ("Waiting for your approval", "Nothing happens until you choose") |
| User control and freedom | 3 | Stop, edit, answer again; the list cannot be dismissed at 768 px |
| Consistency and standards | 2 | Three horizontal axes on the answer screen; approval card wider than the answer |
| Error prevention | 4 | Side effects wait for approval; delete asks first |
| Recognition rather than recall | 3 | Rail labels vanish below 1024 px, leaving bare icons |
| Flexibility and efficiency | 3 | Palette and shortcuts; the palette lists itself |
| Aesthetic and minimalist design | 2 | 480 px of chrome at 1440 px; filled "New conversation" outshouts the composer; muddy dark approval wash |
| Help users recover from errors | 3 | Errors say what to do; not exercised in screenshots |
| Help and documentation | 3 | `?` shows shortcuts; no first-run help yet (comes with Files) |

Cognitive load: two competing primary-looking actions on the Ask screen (fails "one main action"),
and at 768 px the reading column is 416 px wide beside a list the person did not ask for.

Fixes: one shared lane for every element; the margin decided by a container query instead of a
1280 px breakpoint (at 1280 px the space beside both lists is only about 800 px); an 80 px rail with
captions at every width (this also gives the Resources button an accessible name at narrow widths,
which it lacked); the list closed by default below 1024 px and opened over the thread; "New
conversation" as a quiet outline button; the approval card on `surface` with an accent border.

### Round 2

- Consistency 2 → 4: question, answer, approval card and composer share one left edge at every width.
- Aesthetic 2 → 3: navigation down to 368 px at 1440 px; one filled control per screen (Send).
- Measured: an answer line at 1440 px held about 80 characters, over the 75 limit.
- Found: in dark, dialog backdrops used `ink` at 25%, which is near-white there, so the page
  turned grey instead of dimming. The palette showed no focused option in dark (`surface` is darker
  than the panel) and listed "Open the command palette" inside itself.

Fixes: lane 38rem → 35rem; a `scrim` token that darkens in both themes; palette focus on `line`;
the palette no longer lists itself.

### Round 3

- Aesthetic 3 → 4 for the screens that exist: lines about 70 characters; dialogs dim the page in
  both themes.
- Flexibility 3 → 4: focused option visible in both themes.
- Still open: the empty state is bare on a 1920 px screen until Files gives it a first action ("Add a
  folder"); the source margin cannot be judged until answers carry sources (Phase 5); the palette
  has no focused option until something is typed.

### Round 4 (Phase 10, round 1)

All nine screens (empty, answer, approval, palette, settings, files, memory, speaking, Forge) at
768, 1280, 1440 and 1920 px in both themes, 72 screenshots in `.cache/screens/p10-r1c/`. Forge is
new to the set. Hallmark's audit list was applied by hand alongside (decision 1).

- Visibility of system status 3 → 4: indexing shows "Reading N of M"; answers name model and device;
  a stopped server now says so instead of asking for a reload (AUDIT 1.5).
- Help and documentation 3 → 4: the empty conversation gives the three first steps when no folder
  is added (AUDIT 1.1).
- Consistency stays 4: Files, Memory and Settings share the 35rem reading column; Forge uses the
  full width for its charts, as planned.
- Found: in the first frame after Forge opened, charts were drawn at a guessed 560 px and ran past
  their cards; they now measure their box before the first paint (`web/e2e/forge.spec.ts`).
- Found: below the margin's width an answer showed its sources only as small markers (AUDIT 1.2).
- Hallmark: no gradient text, glow, glass, emoji or sparkle icons, mascot, nested cards or stock
  phrases; one label ("Invented demo files") and one filled control per screen.
- Still open: the conversation list can hold many items with the same title (seen with test data);
  titles come from the first question, and renaming is in the item's menu.


### Round 5 (Phase 10, round 6)

Eleven screens, the nine above plus Evaluation and Privacy, at the same four widths in both themes:
88 screenshots, taken again after the fixes. The critiques of Phase 10's rounds 2 to 5 are rows in
`docs/AUDIT.md`; this one is too (6.9, 6.10, 6.16).

- Found: each Evaluation section without results said it had not run twice, once as a date line and
  once with its command; the command toggles showed no sign that they open; Privacy's Resources
  heading was smaller than the page's other section headings. Fixed (AUDIT 6.10).
- Found: the Privacy page made the whole window scroll as well as its own area. Fixed, with a browser
  test over every screen (AUDIT 6.9).
- Hallmark and section 11: no banned pattern; status in words ("Connection guard on", "Not run yet",
  "online only (not downloaded, and not read)"); the two new rail entries fit at 768 px.
