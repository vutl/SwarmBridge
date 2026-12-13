"""Pre-declared A2 objective choice (planner v3): among the non-terminal v3 objectives evaluated by PAIR3 under the
tuned receiver, pick the one with the highest candidate-level Spearman correlation with the realised dAP;
ties (difference < 0.005) are broken by the lower mean decision regret. usage: plan3_choose.py <pair_json>"""
import json
import sys

d = json.load(open(sys.argv[1]))
al, rg = d["alignment_candidate_level"], d["decision_regret_dAP"]
c = [(k[5:], al[k]["spearman_dAP"], rg[k]["mean"]) for k in al if k.startswith("p_v3_") and "t" not in k[5:].replace("wt", "t")]
best = max(x[1] for x in c)
pick = min((x for x in c if best - x[1] < 0.005), key=lambda x: x[2])
sys.stderr.write(" ".join(f"{k}:{s:.3f}/{r:.2e}" for k, s, r in c) + f" -> {pick[0]}\n")
print(pick[0])
