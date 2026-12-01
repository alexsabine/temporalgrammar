# Two museums and a tunnel: a three-minute film

**Status: a draft for Alexander Sabine to correct.** The narration is written in the first person for his voice. This is the fourth cut, made to his notes on the first three; he has not yet approved the wording. The ideas are taken from the wall texts of his own Blake museum (quoted in the right-hand column) and from his brief; the wording that joins them is the editor's.

Length: 3:00. About 370 words, spoken at a steady pace with little slack: roughly 2.7 words a second in the opening and the network passage.

**Nobody but the maker is named.** The second museum is described only as "a lab about how chemistry became life". The person it was made for does not know about it and must not be named in the film, its captions, its file names or anything published with it.

| time | picture | narration | where the idea comes from |
|---|---|---|---|
| 0:00 | The great court of the Blake museum. | This is a museum. It has no building. It opens in a browser, and you can walk around. | |
| 0:07 | The three-time clock. | I'm Alexander Sabine. I made it to ask one question: what is worth teaching, right now? | |
| 0:14 | Blake's *Newton*, seated on his rock. | This is William Blake's Newton. Behind him the rock is covered in living colour, and he is not looking at it. Blake does not ask him to put down the compasses. He asks him to look up. | The museum's label for *Newton*, nearly word for word. |
| 0:28 | The board called *Single vision*. | In 2026 we are all Newton. Machines draw maps faster than we can check them. So the skill is to use a model, and notice that it is one. | "Every exhibit here asks you to use a model, and to notice that it is one." |
| 0:38 | *How long is the coast?*: the ruler shrinks. | How long is a coastline? It depends on your ruler. | The board. |
| 0:43 | *How good should a map be?*: the map sharpens to 1:1. | A map as detailed as the land would be as big as the land. | The board, after Borges. |
| 0:48 | *Two heavens*: Ptolemy's machine, then Copernicus's. | Two machines for the heavens, drawing the same sky. | The board: "Switch models. The sky does not notice." |
| 0:53 | *A deep map*: layers laid down. | One place, in layers, with room for yours. | The board. |
| 0:58 | *Where the edges meet*. | Each circle is a map, made from where someone started. Laid over each other, nothing can surprise you. Pulled apart, nothing meets. Learning happens where the edges meet. | The board's own captions. |
| 1:14 | *No group can hold the map*: people and groups are added. | No single group can hold the whole map. | The board's title. |
| 1:21 | *Deeper past, wider future*: the past grows from 2 things to 61, and the ways to combine them fan out. | Everyone arrives carrying a history. Bring more histories into the conversation, and what can happen next grows wider. I call that widening the relational light cone. | The board ("the deeper the past, the wider the door") and his brief. "Relational light cone" is his phrase; it is not in the museum's texts. |
| 1:31 | *A network of labs*: two buildings joined by a tunnel, and dashed circles for places not yet built. | So picture not one museum but a network: a lab, a classroom, a studio, a field station, each built by the people who know it, and joined by tunnels. Learning at the frontier, distributed. | The lab's network board; the museum's "positive alignment has to be a distributed act"; his brief. |
| 1:43 | The tunnel; LUCA at the lab's entrance; the hall of mirrors. | This one already has a neighbour: a lab about how chemistry became life, with a small cell called LUCA for a guide. | |
| 1:53 | *A strange loop*; *The ship of Theseus*; *The snowflake*; the vortex; the double pendulum. | And it has to be alive. A camera looking at its own screen. A ship rebuilt plank by plank. Is it the same ship? A snowflake with an endless edge. A vortex you can spin up. Two pendulums that will not agree. | The boards' own subtitles; his brief. |
| 2:17 | The squiggle game. | None of this is delivered to you. The museum makes a mark, and you turn it into something. Co-created, and co-discovered. | The game's label; his brief. |
| 2:26 | *What shall we tell the child?* | Why now? Because answers are becoming free. A machine hands you one in a second. But learning was never just moving a fact from A to B. | His brief. |
| 2:38 | *Knowledge learned, knowledge lived*. | Knowledge lived has to be walked: through art, culture and drama, the telling and retelling of the human, and more than human, story. | The board, after his essay; his brief. |
| 2:48 | The stream in the garden. | A story to imagine forward, together. Meet at the edges, with equanimity. And bring someone with you. | "So meet the edges with equanimity, and bring more people to them, not fewer." |
| 2:55 | End card. | (no words) | |

## Things the narrator should check before recording

- "In 2026, we are all Newton" and "answers are becoming free" are the editor's phrasing of his position, not quotations.
- "Two machines for the heavens, drawing the same sky" is true of this board, where both models are set to give the same view of Mars; historically the two systems did not agree exactly.
- The montage lines are one-line descriptions of boards that each say more, and what they leave out, on their labels.
- "I call that widening the relational light cone" puts a term in his mouth that the editor has only seen in one message from him. He should confirm the wording and that the board (which counts pairs of things known) is the right picture for it.
- In the network map the second building is relabelled "a lab of origins" for the film only; the real board prints the lab's name.
- The film does not mention CRR. The Blake museum treats it as one person's picture, held with a caution, and three minutes is not long enough to give it that caution.

## Narration

`two_museums_silent.mp4` has the words as captions and a silent sound track. It is cut to the timings above, so a recorded narration that follows them will fit. `narration.srt` has the same words as timed subtitles.

No voice model for Alexander Sabine was found in this repository. Nothing in the film is spoken, and no synthetic voice has been used to stand in for his.

## How the picture was made

`make/cap.js` opens the museums in a headless browser with a virtual clock and takes one screenshot per film frame (12 a second), so motion is even however slowly the machine draws. `make/shots.js` is the shot list as code. `make/compose.py` lays the frames on the timeline, adds the captions and the end card, and writes the subtitles; ffmpeg then encodes at 24 frames a second with a silent stereo track. Rendering took well over an hour on a machine with no graphics card. The paths in those three files are the scratch paths used at the time and would need changing to run again.

# The narrated version: `two_museums_darwin.mp4`

A second version for the Active Inference Institute symposium, made at Alexander Sabine's request: lighter in tone, and narrated by a synthetic voice presented as **a machine's guess at Charles Darwin**. Darwin left no recording; nobody knows how he sounded. The narrator says so in its first sentence, the end card says so again, and adds "He said none of this."

Three minutes exactly. The pictures are cut to the spoken narration, with about a second of air between passages.

| picture | narration |
|---|---|
| The great court. | Good day. I am not Charles Darwin. Nobody recorded his voice, so a machine has guessed at it. That makes me a model, and this is a museum about models. |
| The three-time clock. | It has no building, you may walk about in it from your armchair, and it asks what is worth teaching, just now. |
| Blake’s *Newton*. | Mr Blake's Newton. Behind him the rock is covered in living colour, and he is not looking. I sympathise. I spent eight years on barnacles. Blake does not ask him to put down the compasses. He asks him to look up. |
| *Single vision*. | You call it precision, I gather. Hold a model too tightly and it goes transparent. You see with it, and not through it. |
| *How long is the coast?* | How long is a coastline? It depends on your ruler. |
| *Two heavens*: Ptolemy, then Copernicus. | Two machines for the heavens, and the same sky from both. Model comparison, with gears. |
| *Where the edges meet*. | Two circles. Each is a map, made from where someone began. Lay one upon the other: no surprise, and nothing to learn. Pull them apart, and nothing meets. Learning happens at the edges. A duet for one, I am told. |
| *No group can hold the map*, then the pond of frogs (*What happens when there are many of us?*). | No single group can hold the whole map. So bring in more histories, and what may happen next grows wider. Widening the relational light cone, they call it. I would have called it a voyage. |
| *A network of labs*, relabelled for the film. | So picture not one museum, but an entangled bank of them. A laboratory, a classroom, a studio. Each built by those who know it, and joined by tunnels. Learning at the frontier, distributed. |
| The tunnel, LUCA, the hall of mirrors. | This one has a neighbour already, about how chemistry became life. Its guide is a small cell named LUCA. An ancestor of mine, and of yours. |
| *A strange loop*. | And there is play. A camera gazing at its own screen. |
| *The ship of Theseus*. | A ship rebuilt, plank by plank. Is it the same ship? I am rebuilt from old letters, so do not ask me. |
| *The snowflake*. | A snowflake with an endless edge. |
| The vortex. | A whirlpool. |
| The double pendulum. | Two pendulums that cannot agree. |
| *How tightly should you hold a belief?* | And the free energy principle? It is here too. One of the maps. Use it, and notice that it is one. |
| The squiggle game. | Nothing here is delivered to you. The museum makes a mark, and you make something of it. |
| *What shall we tell the child?* | Why now? Because answers have become cheap. A machine will hand you one in a second. I am the proof. But learning was never carrying a fact from A to B. |
| *Knowledge learned, knowledge lived*. | It has to be walked. Through art, and culture, and drama. The telling and retelling of the human, and more than human, story. |
| The stream in the garden. | From so simple a beginning. Meet at the edges, with equanimity. And do bring someone with you. |

## What is true and what is play in the narration

- Darwin did spend about eight years on barnacles (1846 to 1854). "An entangled bank" and "from so simple a beginning" are his phrases, from the last paragraph of *On the Origin of Species*. Everything else is invented for him.
- "You call it precision", "a duet for one" and "model comparison" are nods to the active inference audience: precision-weighting, Friston and Frith's paper of that name, and Bayesian model comparison. The film says the free energy principle is "one of the maps" in the museum and is to be used and noticed like the rest. It does not mention CRR, and the CRR room is not in shot.
- "Widening the relational light cone, they call it" attributes the phrase to others. It is the maker's phrase; he should decide whether "they" is right.
- The maker's name is not spoken, because the editor did not know how he pronounces it. It is on the end card.

## The voice

Made on the editor's machine with Piper, an open-source speech synthesiser, using its `en_GB-vctk-medium` model, speaker p274, slowed (length scale 1.229) and lowered in pitch by about 4.5% with a little compression and room echo added in ffmpeg. The model was trained on the CSTR VCTK Corpus (University of Edinburgh), which is licensed CC BY 4.0; the end card carries the credit. The corpus is recordings of real volunteers, so the voice is derived from a real person's, though not presented as theirs.

A first attempt used Piper's `en_GB-alan-medium` voice. It was discarded before anything was sent, because that model is built from one named volunteer's recordings and its upstream licence file reads "All Rights Reserved".

**Nobody has listened to the result.** The editor checked its length, loudness (about -17 LUFS) and that every passage is present, and cannot hear. It will sound like a clear, fairly young British man slowed down, not like an old Victorian. If the symposium wants something better, a human reader or a properly licensed character voice would be the upgrade.

# The sympoiesis version: `two_museums_sympoiesis.mp4`

The third narrated version, made to Alexander Sabine's notes: a British woman's voice, a narrator in the spirit of Donna Haraway's writing, sympoiesis set against autopoiesis, Winnicott and "created and discovered", and a closing line for the Active Inference Institute, 2027. Three minutes exactly.

| picture | narration |
|---|---|
| The great court. | Hello. I am a synthetic voice, stitched together from other people's voices. Nothing makes itself. Hold that thought. This is a museum about models, and it has no building. |
| The three-time clock. | You can walk round it from your sofa. It asks what is worth teaching, just now. |
| Blake’s *Newton*. | Blake's Newton. Lovely shoulders. Behind him the rock is covered in living colour, and he has not noticed. Blake does not ask him to put down the compasses. Only to look up. |
| *Single vision*. | Hold a model too tightly and it goes transparent. You see with it, and not through it. Precision, in the trade. |
| *How long is the coast?* | How long is a coastline? Depends on your ruler. |
| *Two heavens*. | Two machines for the heavens. Same sky. Model comparison, with gears. |
| *Where the edges meet*. | Two circles. Each is a map, made from where someone began. Lay one over the other, and there is nothing to learn. Pull them apart, and nothing meets. Learning happens at the edges. |
| *Living ink*, then the edges board with four circles. | Now. Autopoiesis: the living thing that makes itself. A beautiful idea. But nothing makes itself. The word Donna Haraway uses is sympoiesis. Making-with. A cell is made with its neighbours. A mind, with other minds. A model, with other models. |
| The pond of frogs (*What happens when there are many of us?*). | Why does it matter? Because a thing that made itself would answer to nobody. A thing made-with has relations to keep. Even your Markov blanket was knitted by the neighbours. |
| *No group can hold the map*. | Which is why no single group can hold the whole map. Bring in more histories, and what can happen next grows wider. |
| The squiggle game, drawn on. | Winnicott knew this. He would draw a squiggle, and ask a child to turn it into something. Was the result made, or found? He said: never ask. It is both. Created, and discovered. He called the place where that happens potential space. A good museum is one. |
| *A network of labs*, relabelled for the film. | So picture not one museum, but a compost heap of them. A lab, a classroom, a studio. Each made by the people who know it, and joined by tunnels. Learning at the frontier, made-with. |
| The tunnel, LUCA, the hall of mirrors. | This one has a neighbour already, about how chemistry became life. The guide is a cell called LUCA. Everybody's great-grandmother. |
| *The ship of Theseus*. | And there is play. A ship rebuilt plank by plank. Same ship? Ask the planks. |
| *The snowflake*. | A snowflake with an endless edge. |
| The vortex. | A whirlpool. |
| The double pendulum. | Two pendulums that cannot agree. |
| *How tightly should you hold a belief?* | And the free energy principle? It is here too. One of the maps. Use it, and notice that it is one. |
| *What shall we tell the child?* | Why now? Because answers have become cheap. A machine will hand you one in a second. I should know. But learning was never carrying a fact from A to B. |
| *Knowledge learned, knowledge lived*. | It has to be walked, and walked together. Art, culture, drama. The telling and retelling of the human, and more than human, story. |
| *A strange loop*. | Active inference has learned a great deal about how one model works. The next step is plural. Applying what we know of models, to model models, modelling models. Yes. I heard it too. |
| The stream in the garden. | Meet at the edges, with equanimity. And bring someone with you. |

The end card reads: "Active Inference Institute 2027: applying our knowledge of models to model models modelling models…", then "The narrator is a synthetic voice. She is nobody, and was made with many."

## What to check before it is shown

- **The narrator is not Donna Haraway and does not speak for her.** Her name appears once, for the word *sympoiesis*. "Nothing makes itself" and "making-with" are her phrases, from *Staying with the Trouble* (2016), given from memory and not re-checked against the book. She took the word from M. Beth Dempster, which the film does not say. "Compost heap" is a nod to her; the rest is the editor's.
- **Autopoiesis is treated briskly.** "A beautiful idea. But nothing makes itself" is a provocation, not a refutation. An audience that includes people who work with Maturana and Varela's idea, and with Markov blankets, may want the fairer version: autopoietic systems are also coupled to their surroundings. "Even your Markov blanket was knitted by the neighbours" is a joke with a claim inside it.
- **Winnicott** is paraphrased, not quoted. The squiggle game and "we will never ask the question" (of whether the object was conceived or presented) are his, from *Playing and Reality* (1971); "potential space" is his term. "A good museum is one" is the editor's.
- **"Active Inference Institute 2027" is on the end card as text, at the maker's request.** It has not been cleared with the Institute, and no logo is used. The maker should confirm they are content to be named this way, and that 2027 is the right year: earlier in this project the symposium was called 2026.
- The lab's guide is called "everybody's great-grandmother", which is a joke about the last universal common ancestor and off by a great many greats.

## The voice

Piper `en_GB-vctk-medium`, speaker p225, a woman from southern England, slowed (length scale 1.18), with light compression and room echo and no change of pitch. Same corpus and licence as before (CSTR VCTK Corpus, CC BY 4.0, credited on the end card). **Nobody has listened to it.**

# An earlier version: `two_museums_edges.mp4`

The fourth narrated version and the one intended for the Active Inference Institute. Same pictures and the same voice as the sympoiesis version; the script is more relaxed, teases the audience a little, and puts the free energy principle forward as valuable because it is a model of modelling. Three minutes exactly, with close to a second of air between passages.

| picture | narration |
|---|---|
| The great court. | Hello. I'm a synthetic voice, made out of other people's voices. So, a model. Welcome to a museum about models, presented to a room full of people who model models for a living. No pressure. |
| The three-time clock. | It has no building. You can walk round it from your sofa. |
| Blake’s *Newton*. | This is Blake's Newton. Lovely shoulders. He is so pleased with his diagram that he has not noticed the rock he is sitting on. Blake doesn't ask him to put the compasses down. Just to look up now and then. |
| *Single vision*. | Hold a model too tightly and it goes transparent. You stop seeing it, and start seeing with it. You would call that precision. Blake called it single vision. |
| *How long is the coast?* | How long is a coastline? Depends on your ruler. |
| *Two heavens*. | Two machines for the heavens. Same sky. Model comparison, with gears. |
| *How tightly should you hold a belief?*, then *Living ink*. | So here is why the free energy principle earns its room. It is not a map of the world. It is a map of map-making. It says what any modeller must be doing, which helps you catch yourself doing it. |
| *Where the edges meet*. | Two circles. Each is a map, made from where somebody started. Put one on top of the other: no surprise, nothing to learn. Pull them apart: nothing meets. Learning happens at the edges. It always did. |
| The edges board with four circles, then the pond of frogs. | And nobody does it alone. Autopoiesis says the living thing makes itself. Lovely idea. Donna Haraway prefers sympoiesis: making-with. Even your Markov blanket was knitted by the neighbours. |
| *No group can hold the map*. | Which is why no single group gets to hold the whole map. Not even this one. Sorry. |
| The squiggle game, drawn on. | The process matters. Winnicott would draw a squiggle, and ask a child to turn it into something. Was the result made, or found? He said: never ask. Created, and discovered. Both. That is what a good model feels like from the inside. |
| *A network of labs*, relabelled for the film. | So picture not one museum, but a compost heap of them. A lab, a classroom, a studio. Each made by the people who know it, and joined by tunnels. |
| The tunnel, LUCA, the hall of mirrors. | This one already has a neighbour, about how chemistry became life. The guide is a cell called LUCA. Everybody's great-grandmother. |
| *The ship of Theseus*. | There is also play. A ship rebuilt plank by plank. Same ship? Ask the planks. |
| *The snowflake*. | A snowflake with an endless edge. |
| The vortex. | A whirlpool. |
| The double pendulum. | Two pendulums that will never agree. Like reviewers. |
| *What shall we tell the child?* | Why now? Because answers have got cheap. A machine will hand you one in a second. I should know. What it cannot hand you is the finding out. |
| *Knowledge learned, knowledge lived*. | That has to be walked, and walked together. Art, culture, drama. The telling and retelling of the human, and more than human, story. |
| *A strange loop*. | So that is the job, in 2026 and beyond. Models, modelling models, who model models. And learning to see through them. Yes. I heard it too. |
| The stream in the garden. | Meet at the edges, with equanimity. And bring someone with you. |

The end card reads: "For the Active Inference Institute: models modelling models who model models, and how to see through them, in 2026 and beyond", then the note that the narrator is a synthetic voice, and the voice credit.

## What to check before it is shown

- **"It is not a map of the world. It is a map of map-making."** This is the film's one claim about the free energy principle, and it is the editor's wording of the maker's brief. People in that room hold different views on what the principle is (a principle, a method, a model); the maker should be happy to stand behind this one.
- **The jokes are at the audience's expense, gently:** "a room full of people who model models for a living. No pressure", "Not even this one. Sorry", "Two pendulums that will never agree. Like reviewers." Any of them can be cut without disturbing the picture.
- **Autopoiesis** is now handled more lightly ("Lovely idea. Donna Haraway prefers sympoiesis"), without the earlier "nothing makes itself". The Markov-blanket joke stays.
- Everything listed under the sympoiesis version about Haraway, Winnicott and naming the Institute still applies. The year question is settled by the maker's own wording, "in 2026 and beyond".
- **Nobody has listened to it.**

# The current version: `two_museums_process.mp4`

The narrated version intended for the Active Inference Institute, as revised to the maker's latest notes. It supersedes every earlier file. This revision is a general polish for smoothness and warmth:

- **Whole sentences, with breath between them.** Earlier cuts split passages into fragments ("A whirlpool.") and butted them together, which sounded abrupt. Every line is now a full sentence; each recording is faded in and out; there is half a second between sentences that belong together and about 1.2 seconds between passages.
- **A plainly positive word for the free energy principle:** "There are a great many models in the world just now. That is why the free energy principle is such a gift."
- **"Yes. I heard it too" is gone.** The close is now "Active inference gives us a way to keep track of the process, and to see through our models as well as with them", then "Meet at the edges, with equanimity. Thank you for having me."
- **The worm is out.** The lab is toured through the round room, the slime mould, the fungus and the dividing spots. The pendulum wave joins the play section.
- **Two small fixes after the maker watched it:** LUCA is now "the ancestor we all share" (the great-grandmother joke is gone), and a full stop after "in 2026 and beyond" gives a 0.6-second pause there, where a colon had given none.
- **The free energy passage was re-balanced at the maker's request:** less of the Gaussian, a brief look at the precision board first, and most of the passage on the living-ink fish.
- Also out, for time: the two heavens, the competing bubbles, paint-a-coat, the murmuration. The teasing lines ("No pressure", "Like reviewers") have gone with the polish.

Three minutes exactly.

| picture | narration |
|---|---|
| The great court. | Hello, and welcome. I am a synthetic voice, made out of other people's voices, which makes me a model. So I feel quite at home in a museum about models. |
| The three-time clock. | It has no building, and you can walk round it from your sofa. |
| Blake’s *Newton*. | This is Blake's Newton, so pleased with his diagram that he has not noticed the rock he is sitting on. Blake only asks him to look up now and then. |
| *Single vision*. | Hold a model too tightly and it goes transparent: you stop seeing it, and start seeing with it. Blake called that single vision. |
| *Precision over precision* (2 s), *How tightly should you hold a belief?* (2 s), then *Living ink* for the rest: the ink gathers itself into a fish. | There are a great many models in the world just now. That is why the free energy principle is such a gift. It is a map of map-making, so it helps us to understand one another's models, and our own. |
| *Where the edges meet*: two circles, apart. | Take two circles, each a map made from where somebody started. |
| One circle is dragged exactly over the other. | Lay one on top of the other, and there is no surprise, and nothing to learn. |
| It is pulled away again. | Pull them apart, and nothing meets. |
| It is brought to the other’s edge; the board reads “Learning happens here” and new dots appear. | Bring them together at the edges, and that is where the learning happens. |
| The pond of frogs. | And nobody models alone. Where autopoiesis says a living thing makes itself, Donna Haraway offers sympoiesis: making-with. Even your Markov blanket was knitted by the neighbours. |
| *No group can hold the map*. | That is why no single group can hold the whole map, as this room well knows. |
| The drift board, seen from inside (drift measured 0.0). | It is also why you cannot measure drift from inside the drift. |
| The same, seen from outside; then the diary. | For that you need a friend outside, or a diary. |
| The squiggle game, drawn on. | So the process matters. Winnicott would draw a squiggle and ask a child to turn it into something. Was the result made, or found? He said never to ask. It is both: created, and discovered. |
| *The paths that were walked*. | The process leaves a trace, too. Nobody planned these paths. People simply walked them. |
| *A network of labs*, relabelled for the film. | So picture not one museum, but a whole compost heap of them, joined by tunnels. |
| The tunnel; LUCA at the lab’s entrance; walking in. | Here is the proof of concept: a second museum, about how chemistry became life. Your guide is a small cell called LUCA, the ancestor we all share. |
| The lab’s round room, with LUCA. | Here are four billion years, painted round a single room. |
| The slime mould (the lab). | A slime mould finds its way between its meals. |
| The mycelium (the lab). | A fungus feels its way through the soil. |
| Spots that divide (the lab). | And one small spot becomes a great many. |
| The hall of mirrors, with LUCA. | Nobody finished any of it. It was all process. |
| *The ship of Theseus*. | There is play here as well. A ship is rebuilt plank by plank, until we wonder whether it is the same ship. |
| *The pendulum wave*. | Fifteen pendulums drift in and out of step. |
| The vortex. | And a whirlpool waits to be stirred. |
| *What shall we tell the child?* | Why does this matter now? Because answers have become cheap, and a machine will hand you one in a second. What it cannot hand you is the finding out. |
| *Knowledge learned, knowledge lived*. | That has to be walked, and walked together, through art and culture, and the telling and retelling of the human, and more than human, story. |
| *A strange loop*. | So that is the happy task, in 2026 and beyond. Models, modelling models, who model models. Active inference gives us a way to keep track of the process, and to see through our models as well as with them. |
| *Where the edges meet*, with four circles. | Meet at the edges, with equanimity. Thank you for having me. |

The end card: "For the Active Inference Institute: models modelling models who model models, and how to see through them, in 2026 and beyond", the note that the narrator is a synthetic voice, and the voice credit.

## What to check before it is shown

- **"The free energy principle is such a gift. It is a map of map-making, so it helps us to understand one another's models, and our own"** and **"Active inference gives us a way to keep track of the process"** are now stated as fact, not possibility, at the maker's request to be positive. They are his position in the editor's words.
- **"A slime mould finds its way between its meals"**, **"A fungus feels its way through the soil"** and **"one small spot becomes a great many"** describe models (a published slime-mould model, the lab's own hyphal sketch, the Gray-Scott system). Each board says what it leaves out.
- **"Nobody finished any of it. It was all process"** is a flourish, not a finding.
- Everything listed under the earlier versions about Haraway, Winnicott and naming the Institute still applies.
- **Nobody has listened to it.** The smoothing was done by rule (full sentences, fades, longer pauses), not by ear. Sync was checked on a still from each sentence of the edges, drift, lab and play passages.


---

## A second film: `learning_at_the_edges.mp4` (3 min 33 s, 1280×720, narrated, captioned)

Made on 13–14 November 2026 to show what was added after the first film: the circus of illusions, the evolution rooms
in the lab, and the park. Its stated purpose is in its second sentence: all of this is so that knowledge can be learned
at the edges. Captions: `narration_learning_at_the_edges.srt`. No living person is named.

Voice: the same synthetic voice as before (Piper, `en_GB-vctk-medium`, speaker p225; CSTR VCTK Corpus, CC BY 4.0),
length scale 1.18. It says at the start that it is synthetic.

Pictures: captured frame by frame from the three pages with a virtual clock (`make/shoot_edges2.js`), 12 frames a
second, in a headless browser with no graphics card; assembled by `make/compose_edges2.py`. The drone lettering is
shown enlarged (a crop of the wide shot) for the quotation.

### Narration, in order

- **open1**: Hello again. I am still a synthetic voice, and the museum has grown. This is a walk through what is new, and I shall say plainly what it is all for.
- **open2**: It is for learning at the edges. An edge is the place where what you already think meets something that does not fit. Nothing new is ever learned anywhere else.
- **gate**: So behind the garden there is now a gate. And behind the gate, a circus.
- **tent**: Every act in this tent is performed by your own eyes and brain.
- **hybrid**: Stand close, and this is Isaac Newton. Step back, and it is William Blake. The picture did not change. You did.
- **checker**: Square A and square B are the same grey. The board measures them for you, and still you will not see it. That is an edge: what you know on one side, and what you see on the other.
- **ames**: This room is being rebuilt while you watch, and from its window you cannot tell. Only the twins give it away.
- **drum**: And this drum turns whichever way you decide. Two people can stand here and disagree, and both be honest.
- **hall**: Through the purple curtain, two mirrors face each other. Every reflection is a little older than the one before. Slow the light down, and you can watch your own past catching up with you.
- **laser**: You are also given a laser.
- **evo1**: Through the tunnel, the lab of origins has two new rooms. The first belongs to Darwin, and his company.
- **evo2**: The second is for what came after. Genes that drift by luck alone. Landscapes with more than one peak. Helpers who lose inside every group, and win overall. And a tree of life that turns out to be a web.
- **evo3**: Where the scientists still disagree, the labels say so, and give both sides. A disagreement, fairly stated, is an edge you can stand on.
- **park1**: And behind the tent there is a park by the sea, at Felpham, where Blake once lived.
- **ring**: Over the lawn hangs a ring of perfect mirror, thirty metres across. Every reflection in it is worked out ray by ray, including its reflection of itself. And of you.
- **sun**: The Sun stands where the almanac says it should. It gives the ring a shadow with a soft edge, and the ring throws some of the sunlight back onto the grass.
- **art**: Round it stand seven of Blake's pictures, each the size of a house.
- **board**: There is a board that turns the day into night. The Sun really sets.
- **stars**: Then the stars come out. Nearly nine thousand of them, each in its true place, with the Moon and the planets.
- **const**: All eighty-eight constellations are here. From Sussex you can never see them all. So the board will take you to the equator, where you can.
- **party**: And then, because learning should also be a pleasure, there is a party. Six hundred drones rise from the lawn, and write in the sky.
- **quote**: Eternity is in love with the productions of time.
- **close1**: None of this is here to be believed. It is here to be walked up to, tested, and argued with, in company.
- **close2**: That is what an edge is for. Come and find yours. Thank you for watching.

### What has not been checked

Nobody has listened to it: the maker of the film cannot hear. The pictures were checked from contact sheets, not
watched at speed.
