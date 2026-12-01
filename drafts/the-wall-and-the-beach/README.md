# The Wall and the Beach (draft, not linked from the site)

A film on doing, remembering and dreaming. Fifth cut, 11 min 17, 27 November 2026.

- `the-wall-and-the-beach.mp4`: the current cut.
- `src/`: everything needed to rebuild it. `script.json` is the narration; `voice.py` speaks it and writes `timing.json`; `film7.py` draws the frames; `song7.py` writes the score; `cut.py` joins picture, subtitles, score and voice.
- `sim.py` is the sand simulation (run `python3 sim.py 21.5` to remake `sand.npz`, left out here for size). `maths.py`, `maths2.py` and `check.py` are the small simulations behind the curves and the second jigsaw.
- `wall-soft.jpg` is the photograph with the children softened. The unblurred original is not kept here.
- Earlier narrations are kept as `script_v1.json` to `script_v4.json`.

The scripts expect the IM Fell fonts and the Piper voice used when the film was made; their paths are at the top of `film7.py` and `voice.py`.

## The published cut, and the three passages added on 1 December 2026

The film on the site (`museum/films/the-wall-and-the-beach.mp4`) is a later, eight-chapter cut of about twenty minutes. Its source was not kept: `src/` here is the earlier fifth cut.

Three short passages built on Thel's Motto were added to the published cut without rebuilding it. `splice/splice.py` does this:

- it speaks each new line with the film's voice and treatment;
- it holds the film's own frame still at the cut and lays the new pictures and subtitle over it;
- it stretches a moment of the film's own music under the new lines, and cross-fades in and out of it;
- everything after each passage moves later by that passage's length, picture and sound together.

Where they went (times in the cut before the change): chapter one, after "Reach down and push, and nothing moves" (2 min 16 s); chapter six, after Le Guin's bag (11 min 1 s); the close, before "We carry each other through time" (20 min 15 s). `splice/inserted.json` records the new lines and when each is spoken in the new film. `splice/thel_motto.jpg` is the plate (Library of Congress, Lessing J. Rosenwald Collection).

To run it again: `python3 splice/splice.py <the cut before the change> <out.mp4>`, with `FILM_FONTS` and `FILM_VOICE` set as for the other films. The cut before the change is in the repository's history.
