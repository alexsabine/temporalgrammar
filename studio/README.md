# Studio: the raw compositions of every film

Everything needed to re-voice, re-cut or re-render the films in *Learning at the Edges* and on albionrose.ai.
Nothing here is linked from the site.

## What is where
For each film, this folder (`studio/<film>/`) holds the light, editable parts:

| File | What it is |
|---|---|
| `READING_SCRIPT.md` | every line with its start time and time slot: the script to read aloud |
| `timing.json` | the same as data: `cues` = `[start, end, text]` in seconds, and `total` |
| `subtitles.srt` | the current subtitles |
| `source/` | the code and data that made the film: render, music, narration, maths (every plotted number), and small images |

The heavy parts (about 715 MB) are kept out of the website's files, because the site has a 1 GB publishing limit.
They live in the repository's **`studio-media` branch**, one folder per film, mirroring this one. To fetch one film's media:
`git fetch origin studio-media && git checkout origin/studio-media -- studio/<film>/media`
(if that branch is not there yet, the media are still being placed; ask in the chat).

| Asset | What it is |
|---|---|
| `<film>__picture.mp4` | the silent picture, without subtitles where the pipeline allowed (720p) |
| `<film>__music.mp3` | the music only (films that have a score) |
| `<film>__voice.mp3` | the current narration only (the synthetic voice), for reference |

Put downloaded assets in `studio/<film>/media/` (that folder is not committed).

## Films
| Film | Folder | Picture | Music | Lines | Status |
|---|---|---|---|---|---|
| Equanimity | `equanimity` | yes | yes | 66 | on the site |
| The Other Hand | `the-other-hand` | the interactive page, filmed (`drafts/the-other-hand/film/`); the page itself is `drafts/the-other-hand/workshop/`, published at `museum/the-other-hand/` | yes | 39 | on the site |
| The Door | `the-door` | yes | yes | 48 | draft (re-cut 1 December 2026: the ladder followed on) |
| Golgonooza | `golgonooza` | yes | yes | 55 | on the site |
| More than one ruler | `more-than-one-ruler` | yes | yes | 17 | on the site |
| The Wall and the Beach | `the-wall-and-the-beach` | yes | yes | 123 | on the site (six lines spliced in, 2 December 2026: see its reading script) |
| Held | `held` | recording of the interactive piece | narration only | 79 | on the site |
| The potter's wheel | `potters-wheel` | recording of the interactive piece | narration only | per chapter | on the site |
| Two museums and a tunnel | `two-museums` | yes (silent cut) | none | 42 | on the site |
| First face | `first-face` | yes | yes | 47 | draft: needs more work |
| Albion Rose | `albion-rose` | yes | yes | 34 | on albionrose.ai |

## Recording your own voice
1. Open `studio/<film>/READING_SCRIPT.md` and read the lines in order. Leave about a second's pause between lines.
   One continuous recording is easiest (a phone voice memo is fine). Or record one file per line: `001.wav`, `002.wav`, ...
2. In a chat with this repository attached, say for example:
   *"Download the studio assets for The Door from the studio-2026-12 release and put my recording `door-alex.m4a` onto it with `studio/tools/voiceover.py`."*
3. The tool:
   - finds your lines by their pauses and matches them to the script;
   - starts each line at its original time, gently speeding up a line by up to 12% if it overruns;
   - pushes later lines on, and tells you, if a line still won't fit;
   - dips the music under your voice and burns in subtitles;
   - writes `<film>-new-voice.mp4`, with a new `.srt` and `.timing.json` beside it.

   ```
   python3 studio/tools/voiceover.py studio/the-door --voice door-alex.m4a --out the-door.mp4
   ```

   To check the tool, give it the film's own `__voice.mp3` as the recording: every line should land on its original start.
4. **If your pacing differs a lot from the original:** the picture was cut to the old pacing.
   - Run with `--timing-only` to get the new timing.
   - Re-render the picture from `source/` with that timing, so the picture follows your voice.
   - The render scripts contain file paths from the machine that first built them, which need repointing.
   - Each film's `source/` has a renderer named after the film, a `cut.py` (subtitles and mix) and a `song*.py` (music).
5. **For The Other Hand,** which is an interactive page:
   - make the new timing with `--timing-only`;
   - mix your voice with `__music.mp3` into `drafts/the-other-hand/workshop/story.mp3`;
   - copy the timing to `drafts/the-other-hand/timing.json`;
   - run `drafts/the-other-hand/workshop/build.py`.
   - copy the rebuilt page to `museum/the-other-hand/`, and film it again with `drafts/the-other-hand/film/make_film.sh` for the film on the home page.

## House rules for edits
- Plain, precise British English. No sentence starts with "And" or "But".
- Real, verified sources only. Our own models and simulations are labelled as illustrations.
- CRR is never named on screen. No AI model names on pages.
- **Two museums:** the second museum is never named, and the person it was made for must not be named anywhere.
- Before publishing a re-voiced film:
  - Re-encode it with the watermark ball bottom-right (`museum/img/ball.png`) and the title, artist and copyright metadata, as for the other films.
  - Check `main` before pushing, because the site is also edited from other sessions.
