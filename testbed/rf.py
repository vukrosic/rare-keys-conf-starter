"""Rare-feature bed: memorize key -> class with Zipf key frequencies; keys are fixed random dense vectors,
so every key's mapping lives in the shared MLP matrices (Muon) and not in its own table row.
Reports expected val loss under the true key distribution and accuracy per frequency bucket."""
import argparse, json, math, time, torch, torch.nn.functional as F
p = argparse.ArgumentParser()
p.add_argument("--opt", default="muon")          # muon | adam | polar | normuon
p.add_argument("--K", type=int, default=2048); p.add_argument("--C", type=int, default=256)
p.add_argument("--din", type=int, default=128); p.add_argument("--hid", type=int, default=512); p.add_argument("--d", type=int, default=64)
p.add_argument("--alpha", type=float, default=1.0); p.add_argument("--salpha", type=float, default=-1)  # sampling alpha (oracle upsample); -1 = alpha
p.add_argument("--steps", type=int, default=3000); p.add_argument("--bs", type=int, default=128)
p.add_argument("--lr", type=float, default=0.02); p.add_argument("--elr", type=float, default=0.003)
p.add_argument("--beta", type=float, default=0.95); p.add_argument("--wd", type=float, default=0.0)
p.add_argument("--shift", type=float, default=0.0); p.add_argument("--reset", type=int, default=0); p.add_argument("--scratch", type=int, default=0); p.add_argument("--ema3", type=float, default=0.999); p.add_argument("--alpha3", type=float, default=0.0); p.add_argument("--sagmask", default="all"); p.add_argument("--sagc", type=float, default=1.0); p.add_argument("--lw", type=float, default=0.0); p.add_argument("--tag", default=""); a = p.parse_args()
torch.manual_seed(0); torch.set_num_threads(1)
K, C = a.K, a.C
X = F.normalize(torch.randn(K, a.din), dim=1) * math.sqrt(a.din)
Y = torch.randint(0, C, (K,))
r = torch.arange(1, K + 1).float(); pt = r.pow(-a.alpha); pt /= pt.sum()
sa = a.alpha if a.salpha < 0 else a.salpha; ps = r.pow(-sa); ps /= ps.sum()
W1 = (torch.randn(a.hid, a.din) / math.sqrt(a.din)).requires_grad_()
W2 = (torch.randn(a.d, a.hid) / math.sqrt(a.hid)).requires_grad_()
H = (torch.randn(C, a.d) * 0.02).requires_grad_()
mats, vecs = [W1, W2], [H]
def fwd2(x):
    z1 = F.linear(x, W1); a1 = F.silu(z1); z2 = F.linear(a1, W2); return z1, a1, z2, F.linear(F.rms_norm(z2, (a.d,)), H)
def fwd(x): return F.linear(F.rms_norm(F.linear(F.silu(F.linear(x, W1)), W2), (a.d,)), H)
def ns(G, steps=5):
    A, B, Cc = 3.4445, -4.7750, 2.0315; X_ = G / (G.norm() + 1e-7); tr = G.shape[0] > G.shape[1]
    if tr: X_ = X_.T
    for _ in range(steps): M = X_ @ X_.T; X_ = A * X_ + (B * M + Cc * M @ M) @ X_
    return X_.T if tr else X_
def polar(G):
    U, S, Vh = torch.linalg.svd(G, full_matrices=False); return U @ Vh
mom = {id(w): torch.zeros_like(w) for w in mats + vecs}; m2 = {id(w): torch.zeros_like(w) for w in mats + vecs}
ms3 = {id(w): torch.zeros_like(w) for w in mats}
nv = {id(w): torch.zeros(w.shape[0], 1) for w in mats}
SAG = a.opt.startswith('sag')
PERM = torch.randperm(K)
if SAG: D1 = torch.zeros(K, a.hid); A1 = torch.zeros(K, a.hid); D2 = torch.zeros(K, a.d); S1 = torch.zeros_like(W1); S2 = torch.zeros_like(W2)
P2 = torch.randperm(K, generator=torch.Generator().manual_seed(7)); pt_new, ps_new = pt[P2].clone(), ps[P2].clone()
TS = int(a.shift * a.steps) if a.shift > 0 else -1
if a.scratch and TS > 0: pt, ps = pt_new, ps_new
t0 = time.time(); last = torch.full((K,), -1); cnt = torch.zeros(K)
for t in range(1, a.steps + 1):
    if a.scratch and t <= TS: continue
    if t == TS + 1 and TS > 0 and not a.scratch:
        pt, ps = pt_new, ps_new
        if a.reset:
            for k_ in mom: mom[k_].zero_()
    idx = torch.multinomial(ps, a.bs, replacement=True); last[idx] = t; cnt.index_add_(0, idx, torch.ones(a.bs))
    wts = (pt[idx] / ps[idx]) * pt[idx].pow(-a.lw); wts = wts / wts.mean()          # importance weights keep the oracle's objective = true distribution
    if SAG:
        z1, a1, z2, lg = fwd2(X[idx]); z1.retain_grad(); z2.retain_grad()
        loss = (F.cross_entropy(lg, Y[idx], reduction="none") * wts).mean()
    else: loss = (F.cross_entropy(fwd(X[idx]), Y[idx], reduction="none") * wts).mean()
    for w in mats + vecs: w.grad = None
    loss.backward()
    if SAG:
        with torch.no_grad():
            B = a.bs; d1 = z1.grad * B; d2 = z2.grad * B; aa = a1.detach()
            # SAGA: g = batch(g_i - old_i) + sum_k pt_k old_k
            o1 = (D1[idx].T @ X[idx]) / B; o2 = (D2[idx].T @ A1[idx]) / B
            W1.grad += a.sagc * (S1 - o1); W2.grad += a.sagc * (S2 - o2)
            u, first = torch.unique(idx, return_inverse=True)
            pos = torch.zeros(len(u), dtype=torch.long); pos[first] = torch.arange(B)
            ku = idx[pos]
            seen_k = pt[ku] * a.steps * a.bs
            if a.sagmask == "rare": keep = seen_k < 20
            elif a.sagmask == "freq": keep = seen_k >= 20
            else: keep = torch.ones_like(seen_k, dtype=torch.bool)
            pos, ku = pos[keep], ku[keep]
            if a.sagmask == "shuf": ku = PERM[ku]
            wk = pt[ku][:, None]
            S1 -= (D1[ku] * wk).T @ X[ku]; S2 -= (D2[ku] * wk).T @ A1[ku]
            D1[ku] = d1[pos]; D2[ku] = d2[pos]; A1[ku] = aa[pos]
            S1 += (D1[ku] * wk).T @ X[ku]; S2 += (D2[ku] * wk).T @ A1[ku]
    fr = min(1.0, (a.steps - t) / (0.2 * a.steps) + 0.0)          # linear cooldown over last 20%
    with torch.no_grad():
        for w in mats + vecs:
            g = w.grad; k = id(w)
            if a.opt in ("adam", "sagadam") or w is H:
                mom[k].mul_(0.9).add_(g, alpha=0.1); m2[k].mul_(0.95).add_(g * g, alpha=0.05)
                lr = (a.elr if w is H else a.lr) * fr
                bc1, bc2 = 1 - 0.9 ** t, 1 - 0.95 ** t
                w.mul_(1 - lr * a.wd).sub_(lr * (mom[k] / bc1) / ((m2[k] / bc2).sqrt() + 1e-8))
                continue
            mom[k].mul_(a.beta).add_(g); u = g + a.beta * mom[k]
            if a.alpha3 > 0: ms3[k].mul_(a.ema3).add_(g, alpha=1 - a.ema3); u = u + a.alpha3 * ms3[k] / (1 - a.beta)
            o = polar(u) if a.opt == "polar" else ns(u)
            if a.opt == "normuon":
                nv[k].mul_(0.95).add_((o * o).mean(1, keepdim=True), alpha=0.05)
                o2 = o / (nv[k] / (1 - 0.95 ** t)).sqrt().add(1e-8); o = o2 * (o.norm() / (o2.norm() + 1e-8))
            sc = max(1, w.shape[0] / w.shape[1]) ** 0.5
            w.mul_(1 - a.lr * fr * a.wd).sub_(a.lr * fr * sc * o)
with torch.no_grad():
    lo = F.cross_entropy(fwd(X), Y, reduction="none"); acc = (fwd(X).argmax(1) == Y).float()
    val = float((lo * pt).sum())
    seen = pt * a.steps * a.bs
    b = {"n<5": seen < 5, "5-20": (seen >= 5) & (seen < 20), "20-100": (seen >= 20) & (seen < 100), ">=100": seen >= 100}
    accb = {k: round(float(acc[m].mean()), 3) if m.any() else None for k, m in b.items()}
    nb = {k: int(m.sum()) for k, m in b.items()}
rec = {}
for lo_, hi_ in [(1, 5), (5, 20)]:
    m = (cnt >= lo_) & (cnt < hi_)
    ago = a.steps - last
    for q0, q1 in [(0, 300), (300, 1000), (1000, 2000), (2000, 99999)]:
        mm = m & (ago >= q0) & (ago < q1); rec[f'c{lo_}-{hi_}_ago{q0}'] = (round(float(acc[mm].mean()), 3), int(mm.sum())) if mm.any() else None
rec['unseen'] = round(float(acc[cnt == 0].mean()), 3)
out = dict(rec=rec, tag=a.tag, opt=a.opt, lr=a.lr, elr=a.elr, salpha=sa, K=K, val=round(val, 4), acc_w=round(float((acc * pt).sum()), 4), accb=accb, nb=nb, s=round(time.time() - t0, 1))
print(json.dumps(out)); open(__file__.replace("rf.py", "results.jsonl"), "a").write(json.dumps(out) + "\n")
