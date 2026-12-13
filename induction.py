"""Finding and breaking induction heads in GPT-2 small.

An *induction head* implements "[A][B] ... [A] -> predict [B]": at a repeated token it attends
to the token that followed the previous occurrence and copies it.  We
  1. measure how much GPT-2 relies on in-context copying (loss on repeated random tokens),
  2. score every head for induction behaviour and previous-token behaviour,
  3. ablate heads one at a time and together to see which ones the model actually needs,
  4. draw the attention pattern of the strongest head.
"""
import json, torch, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformer_lens import HookedTransformer

torch.manual_seed(0)
model = HookedTransformer.from_pretrained("gpt2", device="cpu")
L, H = model.cfg.n_layers, model.cfg.n_heads
SEQ, BATCH = 50, 8

def repeated_batch(seq_len=SEQ, batch=BATCH):
    rand = torch.randint(1000, 20000, (batch, seq_len))
    bos = torch.full((batch, 1), model.tokenizer.bos_token_id)
    return torch.cat([bos, rand, rand], dim=1)                     # [BOS] r1..rN r1..rN

toks = repeated_batch()
with torch.no_grad():
    logits, cache = model.run_with_cache(toks)
loss_per_pos = model.loss_fn(logits, toks, per_token=True).mean(0).detach()   # (2*SEQ,)
first, second = loss_per_pos[:SEQ].mean().item(), loss_per_pos[SEQ:].mean().item()
print(f"loss first half {first:.2f}   second half (repeat) {second:.2f}")

# ------------------------------------------------------------------ 1. per-position loss
plt.figure(figsize=(9, 3.2))
plt.plot(loss_per_pos.numpy(), lw=2); plt.axvline(SEQ - 0.5, color="k", ls="--", lw=1)
plt.text(SEQ * 0.5, loss_per_pos.max() * 0.9, "random tokens", ha="center"); plt.text(SEQ * 1.5, loss_per_pos.max() * 0.9, "same tokens again", ha="center")
plt.xlabel("position"); plt.ylabel("loss (nats)"); plt.title("GPT-2 small: the second time it sees the sequence, loss collapses"); plt.tight_layout()
plt.savefig("figures/01_loss_per_position.png", dpi=150); plt.close()

# ------------------------------------------------------------------ 2. head scores
induction = torch.zeros(L, H); prev_tok = torch.zeros(L, H)
for l in range(L):
    pat = cache["pattern", l]                                        # (batch, head, q, k)
    # induction: query at position i (second half) -> key at i - SEQ + 1
    ind = pat.diagonal(offset=-(SEQ - 1), dim1=-2, dim2=-1)          # (batch, head, n)
    induction[l] = ind.mean((0, 2))
    prev_tok[l] = pat.diagonal(offset=-1, dim1=-2, dim2=-1).mean((0, 2))

def heatmap(m, title, path):
    plt.figure(figsize=(7, 5)); plt.imshow(m.numpy(), cmap="viridis", vmin=0, vmax=1)
    plt.colorbar(label="mean attention"); plt.xlabel("head"); plt.ylabel("layer"); plt.title(title)
    for l in range(L):
        for h in range(H):
            if m[l, h] > 0.3: plt.text(h, l, f"{m[l,h]:.2f}", ha="center", va="center", color="w", fontsize=7)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
heatmap(induction, "Induction score: attention from token i to the token after its previous copy", "figures/02_induction_scores.png")
heatmap(prev_tok, "Previous-token score: attention from token i to i-1", "figures/03_prev_token_scores.png")

top_ind = sorted([(induction[l, h].item(), l, h) for l in range(L) for h in range(H)], reverse=True)[:6]
top_prev = sorted([(prev_tok[l, h].item(), l, h) for l in range(L) for h in range(H)], reverse=True)[:4]
print("top induction heads:", [(f"L{l}H{h}", round(s, 2)) for s, l, h in top_ind])
print("top previous-token heads:", [(f"L{l}H{h}", round(s, 2)) for s, l, h in top_prev])

# ------------------------------------------------------------------ 3. ablations
@torch.no_grad()
def second_half_loss(hooks):
    lg = model.run_with_hooks(toks, fwd_hooks=hooks)
    return model.loss_fn(lg, toks, per_token=True)[:, SEQ:].mean().item()

def zero_head(l, h):
    def hook(z, hook): z[:, :, h, :] = 0; return z
    return (f"blocks.{l}.attn.hook_z", hook)

base = second_half_loss([])
delta = torch.zeros(L, H)
for l in range(L):
    for h in range(H):
        delta[l, h] = second_half_loss([zero_head(l, h)]) - base
heatmap((delta / max(delta.max().item(), 1e-6)).clamp(min=0), "Loss increase on the repeat when each single head is zeroed (normalised)", "figures/04_ablation_single_head.png")
top_abl = sorted([(delta[l, h].item(), l, h) for l in range(L) for h in range(H)], reverse=True)[:6]
print("most important heads by ablation:", [(f"L{l}H{h}", round(d, 3)) for d, l, h in top_abl])

# ablate groups: top-k induction heads vs k random heads
rng = np.random.default_rng(0); curve_ind, curve_rand = [], []
ks = [0, 1, 2, 3, 4, 6]
for k in ks:
    heads = [(l, h) for _, l, h in top_ind[:k]]
    curve_ind.append(second_half_loss([zero_head(l, h) for l, h in heads]))
    rand_losses = []
    for _ in range(5):
        rh = [(int(x // H), int(x % H)) for x in rng.choice(L * H, size=k, replace=False)]
        rand_losses.append(second_half_loss([zero_head(l, h) for l, h in rh]))
    curve_rand.append(float(np.mean(rand_losses)))
plt.figure(figsize=(6.5, 4))
plt.plot(ks, curve_ind, "o-", lw=2, label="zero the top-k induction heads")
plt.plot(ks, curve_rand, "s--", lw=2, label="zero k random heads (mean of 5)")
plt.axhline(first, color="gray", ls=":", label="loss on unseen random tokens")
plt.xlabel("k heads removed"); plt.ylabel("loss on repeated half"); plt.title("Removing induction heads kills in-context copying"); plt.legend(); plt.tight_layout()
plt.savefig("figures/05_ablation_topk_vs_random.png", dpi=150); plt.close()

# ------------------------------------------------------------------ 4. attention pattern of the strongest head on real text
text = "Mr Dursley was the director of a firm called Grunnings. Mr Dursley was the director of a firm called"
t2 = model.to_tokens(text)
with torch.no_grad(): _, c2 = model.run_with_cache(t2)
s, l, h = top_ind[0]
pat = c2["pattern", l][0, h].numpy(); labels = model.to_str_tokens(t2)
plt.figure(figsize=(9, 8)); plt.imshow(pat, cmap="Blues")
plt.xticks(range(len(labels)), labels, rotation=90, fontsize=7); plt.yticks(range(len(labels)), labels, fontsize=7)
plt.xlabel("attends to (key)"); plt.ylabel("from (query)"); plt.title(f"L{l}H{h} on real text: each repeated word looks at what followed it last time")
plt.tight_layout(); plt.savefig("figures/06_top_head_pattern.png", dpi=150); plt.close()

json.dump(dict(loss_first_half=first, loss_second_half=second,
               top_induction=[dict(head=f"L{l}H{h}", score=s) for s, l, h in top_ind],
               top_prev_token=[dict(head=f"L{l}H{h}", score=s) for s, l, h in top_prev],
               top_ablation=[dict(head=f"L{l}H{h}", loss_delta=d) for d, l, h in top_abl],
               topk_curve=dict(k=ks, induction=curve_ind, random=curve_rand)),
          open("results/summary.json", "w"), indent=1)
print("saved figures/ and results/summary.json")
