# Writing style

[Türkçe](writing-style.tr.md)

How Akort's documentation sounds, and why. Use it for the README, the docs in this
folder, the in-app guide (`frontend/src/content/`) and interface text.

## Who reads this

People who want to train and use their own models on hardware they control: a researcher
with one workstation, a small team sharing a GPU server, a university lab, a company that
cannot send its data to a cloud API. Some know PyTorch inside out, some have never written
a training loop. Many read English as a second language. Nobody reading it was in the room
when the code was written.

## Voice

- Talk to the reader as "you". Say what to do, then why, in that order.
- Plain words and short sentences. One idea per sentence. Prefer the concrete example to
  the general claim: "an 8 GB card fits QLoRA for a 3B model" beats "efficient on
  consumer hardware".
- Be honest about limits. If something is slow, approximate, untested or missing, say so
  where the reader needs to know it, not in a footnote.
- Friendly, not chatty. No jokes, no exclamation marks, no emojis.
- Explain a term the first time it appears, or link to where it is explained.

## Things to leave out

- Internal history. Issue ids (`BUG-…`, `P8`), "live 2026-10-03:" incident notes, the
  names of the machines the project was developed on, and references to how one team
  works. Keep the lesson, drop the story: write "The upload retries after a network
  error, because a dropped connection used to stop a 70 GB publish" instead of the
  incident log.
- Marketing words: powerful, robust, seamless, cutting-edge, comprehensive, effortless,
  leverage, unlock, empower, supercharge, best-in-class, game-changing.
- Filler: "In this section we will…", "It is important to note that…", "Moreover",
  "Furthermore", "Additionally" at the start of a sentence, "simply", "just", "easily",
  a closing paragraph that repeats the section.
- Habits that make text read as generated: a bold phrase at the start of every bullet,
  lists of exactly three adjectives, em dashes in every other sentence, headings phrased
  as questions, every paragraph ending on a summary line. Use bold for interface labels
  (**Queue run**) and the rare warning; use tables only for real comparisons.

## Numbers and hardware

Every measured number says where it was measured. The project was built and tested on
three machines, described on [Test environments](test-environments.md); link there when
you quote a measurement, and phrase it so it stays useful on other hardware ("on the
8 GB reference card this takes 12 minutes; time scales roughly with the number of
tokens"). Do not present one machine's result as a property of Akort.

## Turkish

The Turkish guide and documents are written in Turkish, not translated word for word.
Use the terms the Turkish interface uses (`frontend/src/i18n/tr.ts`): eğitim,
değerlendirme, veri seti, dışa aktarım. Keep technical words Turkish engineers use as
they are (LoRA, checkpoint, GGUF, token). Full Turkish characters, natural word order,
"siz" for the reader. The same rules apply: no internal history, no marketing words.

## Before you open a pull request

Read the page as someone who has never seen the project. If a sentence needs the
author's memory to make sense, rewrite it.
