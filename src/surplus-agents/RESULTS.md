# Results (bets in BETS.md were committed before any outcome was looked at; nothing was changed afterwards)

First shard: 6,670 runs, 618 with an empty patch left out, 6,037 used, 21% resolved. Output in `agents_output.txt`.
A second shard (5,865 runs used) was run afterwards as a repeat: `agents_output_shard1_replication.txt`.

Most of my guesses were wrong, and wrong in the same direction in both shards.

- G0 passed. A place is read at every step, the destination is visited in 99% of runs, S is exactly twice the moves away.
- **G1 wrong. Failed runs do not have more Surplus.** The median run has none at all (15 steps, travel 3). Means: failed
  2.62, resolved 2.14; in the repeat 2.64 and 2.63.
- **G2 wrong, 0 of 4, and reversed.** At equal length the runs that resolved the issue have more Surplus in every
  length class, in both shards (means, failed / resolved: 0.64 / 1.09, 1.68 / 1.77, 3.08 / 3.80, 4.34 / 5.11;
  repeat 0.52 / 1.49, 1.73 / 2.00, 3.69 / 4.51, 4.00 / 6.67).
- **G3 wrong.** On the 76 issues with both a failed and a resolved run, the failed runs had more Surplus in 41% and less
  in 54% (repeat, 68 issues: 43% and 53%). On the same issues the failed runs were longer in 74% (repeat 81%).
- G4: Surplus tells almost nothing about failure (0.511; repeat 0.475, where 0.5 is a coin). Length tells more (0.673;
  repeat 0.676). I guessed 0.55-0.65 for Surplus, wrong; "no better than length" right.
- G5: theorem holds in every run. The every-5th-step reading keeps half the Surplus (0.50; repeat 0.60); I guessed under half.
- G6: runs leave the starting directory far less often than I guessed: 0.5% (32 runs; repeat 0.7%), not 5-30%.
  Those that did almost all failed (31 of 32; repeat all), against 79% of the rest. Few runs, and they are long ones
  (median 31 steps against 15), so this cannot be told apart from length here.

## What it says

On this ruler, going away from where you will end up and coming back is not a mark of a failing run. If anything it goes
with success: a run that solves the issue more often leaves the file to look at something else (a test, a caller, a
script that reproduces the fault) and returns. What marks failure is length. Failed runs go on longer without moving
about more; they stay near one place.

So the idea that off-task detours raise Surplus, and that Surplus could therefore flag an agent going wrong, is not
supported by these data in this form. Two limits on that conclusion, both stated before the run: the destination is
the agent's own final patch, so an agent that goes straight to the wrong file has no Surplus; and distance in the folder
tree is one ruler among many. A ruler in the content of the edits (lines written and then undone) was not built.
Nothing here concerns escaping a sandbox.
