# Surplus in the sky: the planets. Definitions and bets, written before anything was computed

(First filed under "astrology" through a mistyped word; the check is astronomy and is unchanged.)

Astrology reads the planets as seen from Earth, along the zodiac. A planet's place is its ecliptic longitude. Seen from
Earth it mostly moves forward, and at intervals it turns back (retrograde) and then forward again.

**The two rulers.** The Mole stands on Earth: the trace is the planet's geocentric longitude, day by day. The Eagle stands
at the Sun: the trace is its heliocentric longitude. Surplus of a trace, as in `eagle-mole-mathematics/MATHEMATICS.md`:
travel minus direct distance, S = sum |step| - |last - first|. By Lemma 2, S is twice the total of the backward steps.

**Data.** Positions from the PyEphem library (VSOP87 theory; Pluto from its own series), longitudes in the zodiac of date,
one position a day at 0h UT from 1 January 1900 to 1 January 2100. Bodies: Sun, Moon, Mercury to Pluto.
This checks the sky astrology uses. It does not check anything astrology says about people or events.

A1 The Eagle sees no Surplus: heliocentric S = 0 for Mercury to Pluto.
A2 Sun and Moon, seen from Earth: S = 0.
A3 Instrument: S = 2 x (sum of retrograde arcs) to within 1e-6 degrees for every body.
A4 Number of retrograde spells in the 200 years. My guesses, from synodic periods: Mercury 630, Venus 125, Mars 94,
   Jupiter 183, Saturn 193, Uranus 198, Neptune 199, Pluto 199. Right if within 2 of each.
A5 Surplus per degree of direct distance, S / |last - first|. My guesses: Mercury 0.20-0.30, Venus 0.04-0.07,
   Mars 0.05-0.10, Jupiter 0.5-0.7, Saturn 0.9-1.2, Uranus 1.6-2.1, Neptune 2.2-2.9; rising at every step from Mars outward.
A6 Coarse time loses Surplus. Reading the same trace every 30 days never shows more Surplus than reading it daily (a
   theorem for a sub-sampled trace with the same ends; checked as an instrument test). My guess: read once every 365 days,
   Jupiter to Pluto show no Surplus at all.
A7 The Surplus belongs to the watcher. Put the watcher on Mars instead (positions built from the heliocentric ones,
   light-time ignored; the same construction from Earth must agree with the library's geocentric longitude to 0.1 degree
   for Jupiter). My guess: Jupiter's Surplus per degree is larger seen from Mars than from Earth, and Earth, seen from
   Mars, has a Surplus where the Sun seen from Earth has none.
