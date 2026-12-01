# The Door: lesson three of four (draft, unpublished)

**Status:** finished as an MP4 with a synthetic voice; **not on the site**. Not linked from any page.
Alexander plans to record the narration himself (see `READING_SCRIPT.md`). After that, the MP4 is re-cut and goes into
*Learning at the Edges* on `index.html`, after *The Other Hand* (`../the-other-hand/`) and before *Golgonooza*.

**What it is:**
- The film opens "Last time, the smith struck when he had seen enough", then asks a question from before the first blow: why does he look at all?
- There are two reasons to act: to get something (Blake's *I want! I want!*, the ladder to the moon) or to find something out.
- Blake's ladder to the moon is followed to its next plate (*Help! Help!*) and to the machines now being built: more chips, more power, one more rung. Wanting can add rungs; it cannot tell anyone whether the ladder reaches.
- Thel's motto is kept only as an echo here ("Blake put that to an eagle and a mole"). The motto itself is in *The Wall and the Beach*.
- About 7 min 19 s.

**Files:**
- `the-door.mp4`: the current cut (synthetic voice, subtitles burned in).
- `script.json` (current), `script_v2.json`, `script_v1.json`, `script-draft.md`: the narration. `READING_SCRIPT.md`: for Alexander to read.
- `door.py`: renders the frames. Usage: `door.py <t0> <t1> [stride]` writes `frames/%05d.jpg`. The plates it shows are in `img/`,
  already cropped (Library of Congress, Lessing J. Rosenwald Collection). The IM Fell fonts are found through the environment
  variable `FILM_FONTS` (the `files` folder of the npm package `@fontsource/im-fell-english`).
- `cut.py`: subtitles and the final mix into the MP4. `subs.txt` and `subs/`: the subtitle text and images.
- `maths.json` / `maths.py`: every plotted number. `timing.json`: when each line is spoken.
- `voice.py`: synthetic narration (Piper, en_GB-vctk p288). The voice model is found through `FILM_VOICE`. `song_door.py`: the score.
- `sheet.jpg`, `t_*.jpg`: stills and a contact sheet for checking.

**To rebuild:** `voice.py` → `song_door.py` → `door.py 0 <end>` → `cut.py`.

**House rules for any edits:**
- Plain, precise British English. No sentence starts with "And" or "But".
- Real, verified sources only. Our own models are labelled as illustrations.
- Never name CRR on screen. No AI model names on pages.
- Check `main` before pushing. The site's `main` branch is also edited from other sessions.
