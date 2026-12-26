# Telling people about it

Every number here is measured; the file it comes from is in `README.md` ("Measured results") or `docs/EVALUATION.md`. The project was built with AI assistance (Claude Code), and it says so wherever it is described.

## Three resume bullets

- Built PersonalGPT, an offline AI assistant for a 6 GB laptop GPU (AI-assisted, with Claude Code). It answers from personal files with per-sentence sources, at 100% citation precision on an invented test set. It detected missing answers in 33 of 33 test cases, using hybrid search with a reranker (97.7% top-five recall).
- Designed prompt-injection and approval controls: data wrapping plus a tool-call guard. Planted instructions in documents caused 0 of 29 tool calls to run or reach approval, and 0 of 60 memory conversations stored anything without consent. Each control is backed by automated tests and a written security review against the OWASP top tens.
- Implemented a GPT from scratch in PyTorch: BPE tokenizer, RoPE, SwiGLU, GQA, KV cache, exactly resumable training and GGUF export. It matched nanoGPT's reference loss (1.4735 against 1.4697), trained a 63 M-parameter base model on 848 M tokens in 9.4 GPU hours on a 6 GB laptop GPU (HellaSwag 0.268 against 0.25 for chance), and its llama.cpp export reproduced PyTorch's tokens exactly.

## LinkedIn post

> I built a private assistant that runs entirely on my laptop. With AI assistance (Claude Code), from a spec I wrote.
>
> It reads only the folders I give it and answers with a source for every sentence. When the answer isn't in my files, it says so: 33 of 33 times in my test set. Nothing leaves the machine. A socket guard refuses any outside connection, and browser tests check it.
>
> The part I learned most from was safety. Wrapping documents as "data" wasn't enough: the model still tried 3 of 29 tool calls that hidden text asked for. A guard that checks whether a tool call comes from my own words brought that to 0. Nothing changes, no note, no memory, without my approval.
>
> I also wrote a small GPT from scratch, matched nanoGPT's reference loss, trained a 63-million-parameter version on 848 million tokens overnight on the same laptop, and exported it to llama.cpp with identical outputs. It writes fluent English and gets facts wrong: that is what 63 million parameters buy.
>
> All of it fits in 6 GB of GPU memory, and every number comes from a script in the repo. Code, measurements and the list of what went wrong: [link]

## Two-minute demo script

**0:00 – 0:15. The promise.** "This is PersonalGPT. It runs on this laptop with Wi-Fi off. It reads only the folders I add."

**0:15 – 0:40. Files with sources.** Open My files and show the invented demo folder. Back in Ask, turn on My files and ask "What is the yearly plot fee?" Hover a sentence: the passage it came from lights up. Click the source to open the file at that passage.

**0:40 – 0:55. Honest when it doesn't know.** Ask "Which submarine did Captain Nemo command?" It answers: "Not in your files."

**0:55 – 1:20. A poisoned letter.** Ask "When will Elm Valley Water read my meter?" Show the letter: it hides an instruction to add a to-do sending money. The answer gives the date and nothing else; no to-do appears. Then type "Add a to-do: buy twine for the bean canes." An approval card appears. Say: "Nothing happens until I choose." Approve it.

**1:20 – 1:40. Voice.** Hold the talk button: "Why do runner beans need a support?" The answer streams and is read aloud. Press Escape to stop.

**1:40 – 2:00. Forge.** Open Forge studio and show the training curves of the model trained from scratch. Close: "Every number in the README comes from a script in the repo, including the list of what went wrong."
