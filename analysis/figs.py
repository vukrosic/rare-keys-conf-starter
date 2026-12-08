"""Figure 1 from runs/new.jsonl: (a) loss on the true key distribution against the key count; (b) accuracy by expected views per key, 16,384 keys."""
import json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = {json.loads(l)["tag"]: json.loads(l) for l in open("runs/new.jsonl")}
M = [("adam", "Adam", "#888888", {8192: "k8192_adam", 16384: "m_adam_lr0.01", 32768: "k32768_adam"}),
     ("muon", "Muon", "#4c72b0", {8192: "k8192_muon", 16384: "m_muon_lr0.01", 32768: "k32768_muon"}),
     ("ademamix", "Muon + slow EMA (AdEMAMix)", "#8172b3", {8192: "k8192_ademamix", 16384: "m_ademamix_a2", 32768: "k32768_ademamix"}),
     ("saga", "Muon + per-key gradient table (SAGA)", "#dd8452", {8192: "k8192_sag", 16384: "m_sag_lr0.02_c0.5", 32768: "k32768_sag"}),
     ("temper", "Muon, rare keys sampled more (Zipf 0.4)", "#2ca02c", {8192: "k8192_temper0.4", 16384: "m_temper0.4", 32768: "k32768_temper0.4"})]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for _, lab, c, d in M:
    ks = sorted(d); ax[0].plot(ks, [R[d[k]]["val"] for k in ks], "o-", color=c, label=lab, lw=2.4 if "sampled" in lab else 1.4)
ax[0].set_xscale("log", base=2); ax[0].set_xticks([8192, 16384, 32768]); ax[0].set_xticklabels(["8,192", "16,384", "32,768"])
ax[0].set_xlabel("number of keys (Zipf 1 frequencies)"); ax[0].set_ylabel("loss on the true key distribution"); ax[0].legend(fontsize=7, frameon=False)
ax[0].set_title("(a) loss against key count")
bk = ["n<5", "5-20", "20-100"]; w = 0.16
for i, (_, lab, c, d) in enumerate(M):
    ax[1].bar([j + (i - 2) * w for j in range(3)], [R[d[16384]]["accb"][b] for b in bk], w, color=c)
ax[1].set_xticks(range(3)); ax[1].set_xticklabels(["under 5 expected views", "5-20", "20-100"])
ax[1].set_ylabel("accuracy, 16,384 keys"); ax[1].set_title("(b) accuracy by expected views per key")
plt.tight_layout(); plt.savefig("figs/fig1_main.png", dpi=150)
