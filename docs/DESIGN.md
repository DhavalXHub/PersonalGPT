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
- Below 1280 px the margin folds away; a marker opens its passage in the side sheet.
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
  1.0625 answer · 1.25 h3 · 1.5 h2 · 1.875 h1. Answer text 17 px / 1.65 at a 68ch measure.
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

Neutrals are tinted towards the accent's hue so the page reads as paper, not grey. Status always
pairs an icon and a word with any colour.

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

## Critique log

Rounds are recorded here with screenshots under `docs/screenshots/`.
