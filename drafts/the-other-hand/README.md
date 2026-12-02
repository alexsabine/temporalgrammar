# The Other Hand: lesson two of four (draft, unpublished)

**Status:** finished as an immersive piece and as a film, both with a synthetic voice; **on the site** since 2 December 2026, after *Equanimity*.
Alexander plans to record the narration himself (see `READING_SCRIPT.md`). After that, the film is made again from his voice and goes into
*Learning at the Edges* on `index.html`, between *Equanimity* (lesson one) and *Golgonooza* (lesson four).
Lesson three is `../the-door/`.

**What it is:**
- "Los's workshop" is a smithy in three.js. The camera pans through it while the story is told: Los the blacksmith,
  "Los is by mortals named Time", chronos and kairos, knowing *when* to strike.
- Blake's Los pictures hang on the walls, and there is a door.
- Afterwards the visitor can play the hammer strike, striking the hot iron when it is in the right band.

**Files:**
- `workshop/index.html`: the built page. Open it directly; it plays `workshop/story.mp3` in time with `workshop/story_timing.json`.
- `workshop/index.src.html`: the source. `workshop/build.py` fills in the timing, script and maths, and copies the narration in.
- `workshop/game.js`, `fire.js`, `physics.js`, `g.js`, `live.js`, `shoot.js`: the game, forge fire, physics and helpers.
  `three.min.js` is the rendering library.
- `workshop/img/`: Los's forge, Los at the door, Urizen (Blake; public domain).
- `workshop/shots/`: contact sheets of the story, the plates, and phone and landscape layouts.
- `script.json`: the narration, in passages. `timing.json`: when each line is spoken, plus the hammer blows. `maths.json` / `maths.py`: every plotted number.
- `voice.py`: synthetic narration (Piper, en_GB-vctk p288). The model path inside is from the original build machine.
- `song_fire.py`: the score.
- `the-other-hand-narrated.mp3`: narration and score, 6 min 11 s. `the-other-hand-score.mp3`: score only.
- The film, 6 min 11 s, is `museum/films/the-other-hand.mp4` (kept in one place only, because the site has a size limit). It is the workshop page filmed frame by frame in its story mode, with the narrated soundtrack.
  `film/make_film.sh` makes it again (`film/capture.js` does the filming). On the site the film sits beside a link to the live workshop, as *At the Potter's Wheel* and *Held* do.
- `READING_SCRIPT.md`: the script for Alexander to read aloud, with recording instructions.

**To change the words:** edit `script.json`, re-run `voice.py` (or align a human recording to `timing.json`),
re-run `song_fire.py`, then `workshop/build.py`.

**House rules for any edits:**
- Plain, precise British English. No sentence starts with "And" or "But".
- Real, verified sources only. Our own models are labelled as illustrations.
- Never name CRR on screen. No AI model names on pages.
- Check `main` before pushing. The site's `main` branch is also edited from other sessions.
