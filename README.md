<p align="center"><img src="assets/banner.gif" width="860"></p>

<p align="center"><a href="STORY.md">📖 read the story behind this project</a></p>

# 🔬 induction-heads-lab

**Finding, measuring and breaking the attention heads that let GPT-2 copy from its own context.**

<p align="center"><img src="figures/06_top_head_pattern.png" width="640"></p>

An *induction head* implements the rule **`[A][B] … [A] → predict [B]`**: when the model sees a token it has
seen before, the head looks at whatever came *after* the previous occurrence and copies it forward. These
heads are the mechanism behind a big chunk of in-context learning ([Olsson et al., 2022](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)).
This repo reproduces the whole story on GPT-2 small (124M) with [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens), on a laptop CPU, in ~15 minutes.

```bash
pip install -r requirements.txt
python induction.py        # writes figures/*.png and results/summary.json
```

## What I found

**1. The model is 30× better the second time it sees a sequence.** Feed GPT-2 fifty random tokens, then the
same fifty again. Loss on the first half: **12.4 nats** (pure guessing). Loss on the repeat: **0.41 nats**.
The only way to do that is to copy from context.

<p align="center"><img src="figures/01_loss_per_position.png" width="700"></p>

**2. Five heads do almost all of the copying.** For every head I measure how much attention a token in the
repeated half pays to *the token right after its earlier copy* (the induction position). Most heads score
≈0; a handful score ≈0.9:

| head | induction score |
|---|---|
| L5H5 | 0.92 |
| L6H9 | 0.90 |
| L7H10 | 0.90 |
| L5H1 | 0.89 |
| L7H2 | 0.82 |

Same heads as in the original Anthropic paper — nice to see the method reproduce.

<p align="center"><img src="figures/02_induction_scores.png" width="520"></p>

**3. They need a "previous-token" head to work.** Induction is a two-step circuit: an earlier head writes
*"the token before me was X"* into each position, so a later head can search for *"a position whose previous
token is the one I'm looking at now"*. The previous-token head in GPT-2 small is **L4H11** (score 0.99) —
one layer *before* the first induction heads, exactly where the circuit needs it.

<p align="center"><img src="figures/03_prev_token_scores.png" width="520"></p>

**4. Ablation: redundancy, then collapse.** Zeroing the output of each head one at a time shows which heads
the model actually *needs* (not just which ones attend in the right place). Then I remove the top-k induction
heads together versus k random heads:

| heads removed | top-k induction heads | k random heads |
|---|---|---|
| 0 | 0.41 | 0.41 |
| 1 | 0.44 | 0.41 |
| 3 | 0.49 | 0.46 |
| 4 | **1.40** | 0.43 |
| 6 | **4.97** | 0.88 |

Removing one or two induction heads barely hurts — the others cover for them. Remove four and the loss
triples; remove six and in-context copying is essentially gone (12× worse), while random heads do nothing.
That is the signature of a real, redundant circuit rather than a statistical coincidence.

<p align="center"><img src="figures/05_ablation_topk_vs_random.png" width="560"></p>

**5. It is the same thing on real text.** The pattern at the top of this page is L5H5 on
*"Mr Dursley was the director of a firm called Grunnings. Mr Dursley was the director of a firm called"* —
every repeated word attends to the word that followed it the first time, and the final *called* is already
looking at *Gr*: the model is about to write *Grunnings*.

## Method in one paragraph

Random-token sequences (tokens 1000–20000, length 50, repeated once, batch 8) are run through
`HookedTransformer("gpt2")` with caching. The induction score of head (l, h) is the mean attention weight on
the diagonal offset −(N−1) of its pattern; the previous-token score uses offset −1. Ablations zero the head's
output (`blocks.{l}.attn.hook_z[:, :, h] = 0`) and re-measure loss on the repeated half; random-head baselines
average five draws. Everything is in [`induction.py`](induction.py) (~120 lines).

## Next steps I'd take

* Mean-ablation instead of zero-ablation, and path patching to show the prev-token → induction edge directly
* The same sweep on Pythia checkpoints to watch the heads *form* during training (the "phase change")
* Do the heads also drive few-shot pattern completion (e.g. `a→1, b→2, c→?`)?
