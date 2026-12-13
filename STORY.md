# *how i broke GPT-2's memory with six lines of code :D*

Mechanistic interpretability always looked like the scary part of ML to me: people opening a transformer and pointing at a specific attention head saying "this one does X". I wanted to know if I could actually do that myself, on a laptop, in an afternoon. Turns out yes, and the result is weirdly satisfying.

## *a small clarification*

This reproduces a known result (Olsson et al., *In-context Learning and Induction Heads*, Anthropic 2022) with [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens). I built it with Claude as a pair programmer; the experiment plan and the ablation design were worked out together, and I'm presenting it as a learning project, not a discovery. The nice part is that the numbers came out matching the paper's heads without me knowing them in advance. learning in public, basically.

## *the question*

An **induction head** does this: `[A][B] … [A] → predict [B]`. When the model sees a token it has seen before, the head attends to whatever followed it last time and copies it. It is the circuit behind a large chunk of in-context learning. Does GPT-2 small have them, which ones, and does it *need* them?

## *step 1: catch the model copying*

Feed GPT-2 fifty random tokens, then the same fifty again. On the first half it has no idea what comes next — loss **12.4 nats**, basically uniform over the vocabulary. On the repeat: **0.41 nats**. Thirty times better. The only way to pull that off is to look back and copy.

## *step 2: find who does it*

For every one of the 144 heads I measured how much attention a token in the repeated half pays to *the token right after its earlier copy*. Most heads: ≈0. Five heads: ≈0.9.

| head | induction score |
|---|---|
| L5H5 | 0.92 |
| L6H9 | 0.90 |
| L7H10 | 0.90 |
| L5H1 | 0.89 |
| L7H2 | 0.82 |

Those are the same heads the paper lists. hohoho. And one layer earlier sits **L4H11**, a *previous-token head* (score 0.99) — the other half of the circuit, the one that writes "the token before me was X" so the induction heads can search for it.

<p align="center"><img src="figures/02_induction_scores.png" width="480"></p>

## *step 3: break it*

Attention patterns show where a head *looks*, not whether the model *needs* it. So I zeroed heads and re-measured the loss on the repeat:

| heads removed | top-k induction heads | k random heads |
|---|---|---|
| 1 | 0.44 | 0.41 |
| 3 | 0.49 | 0.46 |
| 4 | **1.40** | 0.43 |
| 6 | **4.97** | 0.88 |

Remove one or two and nothing happens — the rest cover for them. Remove four and loss triples. Remove six and in-context copying is gone, twelve times worse, while removing six random heads does almost nothing. A redundant circuit that collapses when you take out enough of it. That's the signature of something real.

## *step 4: watch it on real text*

<p align="center"><img src="figures/06_top_head_pattern.png" width="600"></p>

*"Mr Dursley was the director of a firm called Grunnings. Mr Dursley was the director of a firm called"* — in the second sentence every word attends to the word that followed it in the first, and the last *called* already stares at *Gr*. The model is about to write *Grunnings*, and you can see it deciding.

## *what i'd do next*

- mean-ablation instead of zeroing (zeroing pushes activations off-distribution)
- path patching to show the L4H11 → L5H5 edge directly instead of inferring it
- the same sweep on Pythia checkpoints to watch the heads *appear* during training

repo: [github.com/slayaruke/induction-heads-lab](https://github.com/slayaruke/induction-heads-lab)
