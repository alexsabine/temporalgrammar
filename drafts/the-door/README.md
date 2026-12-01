# The Door: lesson three of four (draft, unpublished)

**Status:** finished as an MP4 with a synthetic voice; **not on the site**. Not linked from any page.
Alexander plans to record the narration himself (see `READING_SCRIPT.md`). After that, the MP4 is re-cut and goes into
*Learning at the Edges* on `index.html`, after *The Other Hand* (`../the-other-hand/`) and before *Golgonooza*.

**What it is:**
- The film opens "Last time, the smith struck when he had seen enough", then asks a question from before the first blow: why does he look at all?
- There are two reasons to act: to get something (Blake's *I want! I want!*, the ladder to the moon) or to find something out.
- About 6 min 5 s.

**Files:**
- `the-door.mp4`: the current cut (synthetic voice, subtitles burned in).
- `script.json` (current), `script_v1.json`, `script-draft.md`: the narration. `READING_SCRIPT.md`: for Alexander to read.
- `door.py`: renders the frames. Usage: `door.py <t0> <t1> [stride]` writes `frames/%05d.jpg`. The font and image path `FD`
  inside points at the original build machine and must be repointed.
- `cut.py`: subtitles and the final mix into the MP4. `subs.txt` and `subs/`: the subtitle text and images.
- `maths.json` / `maths.py`: every plotted number. `timing.json`: when each line is spoken.
- `voice.py`: synthetic narration (Piper, en_GB-vctk p288). `song_door.py`: the score.
- `sheet.jpg`, `t_*.jpg`: stills and a contact sheet for checking.

**To rebuild:** `voice.py` → `song_door.py` → `door.py 0 <end>` → `cut.py`.

**House rules for any edits:**
- Plain, precise British English. No sentence starts with "And" or "But".
- Real, verified sources only. Our own models are labelled as illustrations.
- Never name CRR on screen. No AI model names on pages.
- Check `main` before pushing. The site's `main` branch is also edited from other sessions.
