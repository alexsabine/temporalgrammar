# Surplus of an agent's route: definitions and bets, written before any outcome was looked at

**Data.** nebius/SWE-agent-trajectories (Hugging Face): 80,036 runs of a coding agent (SWE-agent, several language models)
on GitHub issues. Each run has the full exchange step by step, the patch it handed in, and whether the patch resolved the
issue. After every step the interface prints the file the agent has open and the directory it is in.
Looked at before writing this: the column names, and the first seven messages and the top of the patch of one run.
First shard only (6,670 runs) unless stated.

**The ruler.** Where the agent ended up is known afterwards: the files changed in the patch it handed in. At each step its
place is the file it has open (or, with none open, its directory). Its distance d is the number of steps through the
folder tree from that place to the nearest patched file (0 when it is in one). This is the Eagle's ruler in the sense
that it needs the destination, which the agent did not have.
Travel = sum of |change in d| over the run, direct = |d at the end - d at the start|, Surplus S = travel - direct,
which is twice the total of the moves away (Lemma 2). Runs with an empty patch have no destination and are left out.

G0 Instrument: a place is read at 95% or more of steps; at least 90% of runs with a patch have a destination that can be
   matched to a place the agent visited. S = 2 x (moves away) exactly.
G1 Runs that failed have more Surplus than runs that resolved the issue (medians). My guess: yes.
G2 The same at equal length, since long runs both wander more and fail more. In four equal-count classes of run length
   (steps), compare median Surplus of failed and resolved runs. My guess: failed is higher in at least 3 of 4.
G3 Same task, different routes (the counterpart of "same start, many routes"). For issues that have both a resolved and
   a failed run in the data: mean Surplus of the failed runs minus mean of the resolved runs, per issue. My guess: above
   zero for more than 55% of issues.
G4 How much it tells. Rank runs by Surplus and by length; the chance that a random failed run ranks above a random
   resolved one (AUC). My guess: Surplus 0.55-0.65, and no better than length alone (within 0.03).
G5 Coarse time loses Surplus: reading every 5th step never shows more Surplus than reading every step, for a run cut
   to the same ends (a theorem; instrument test). My guess: the 5th-step reading keeps under half in the median run.
G6 Leaving the repository. A step is outside when the open file or directory is not under the directory the run started
   in. My guess: 5-30% of runs go outside at least once, and those runs fail more often.
   This is leaving a folder, inside a container built for the purpose. It is not escaping a sandbox, and nothing here tests that.

What this cannot show: Surplus on this ruler is measured against where the agent itself ended up. An agent that walks
straight to the wrong file has none.
