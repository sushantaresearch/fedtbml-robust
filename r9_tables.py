"""Writes manuscript_rev/tab_r9_*.tex from results_rev/r9_numbers.json (run r9_numbers.py first)."""
import json, os; os.makedirs("manuscript_rev", exist_ok=True)
d = json.load(open("results_rev/r9_numbers.json"))
NM = {"fedavg": "FedAvg", "trimmed": "Trimmed mean", "krum": "Multi-Krum", "median": "Coord. median", "geomed": "Geom. median"}
def s(v): return f"{v:+.3f}".replace("-", "$-$") if isinstance(v, float) else v
def pm(t): return f"{t[0]:+.3f} $\\pm$ {t[1]:.3f}".replace("-", "$-$")
A = d["A_train"]; SEL = d["Round9b"]["S_train"]
rows = []
for a in NM:
    g1, g4 = A[f"{a}|gamma1"], A[f"{a}|gamma4"]
    c1, c4 = SEL[f"{a}|gamma1"], SEL[f"{a}|gamma4"]
    rows.append(f"{NM[a]} & {g1['rec_in_clean']:.3f} & {pm(g1['d_in'])} & {pm(g1['d_out'])} & {pm(c1)} & {pm(g4['d_in'])} & {pm(g4['d_out'])} & {pm(c4)} \\\\")
open("manuscript_rev/tab_r9_narrow.tex", "w").write("\\begin{tabular}{lcccccccc}\n\\toprule\nAggregator & \\shortstack{Clean target-line\\\\recall} & \\shortstack{$\\Delta$ target\\\\$\\gamma{=}1$} & \\shortstack{$\\Delta$ other\\\\$\\gamma{=}1$} & \\shortstack{Contrast\\\\$\\gamma{=}1$} & \\shortstack{$\\Delta$ target\\\\$\\gamma{=}4$} & \\shortstack{$\\Delta$ other\\\\$\\gamma{=}4$} & \\shortstack{Contrast\\\\$\\gamma{=}4$} \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
f = lambda t: f"{t[0]:.3f} $\\pm$ {t[1]:.3f}"
B, B0, BC = d["B"], d["B_orig"], d["B_central"]
rows = [f"Federated GCN, 10 rounds of 3 epochs (30 steps) & {f(B0['clean'])} & {f(B0['poisoned'])} & {f(B0['trimmed'])} \\\\",
        f"Federated GCN, 50 rounds of 3 epochs (150 steps) & {f(B['clean'])} & {f(B['poisoned'])} & {f(B['trimmed'])} \\\\",
        f"Centralized GCN, 150 epochs & {f(BC['gcn'])} & -- & -- \\\\",
        f"Local-only GCN, 30 epochs & {f(B0['local_only_30'])} & -- & -- \\\\",
        f"Local-only GCN, 150 epochs & {f(B0['local_only_150'])} & -- & -- \\\\"]
open("manuscript_rev/tab_r9_gnn.tex", "w").write("\\begin{tabular}{lccc}\n\\toprule\nSystem & Clean & \\shortstack{One model-replacement\\\\client, FedAvg} & \\shortstack{Same, trimmed\\\\mean} \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
L, S = d["C_logit"], d["C_sigmoid"]
rows = []
for lr in ("0.2", "2.0"):
    for a in NM:
        k = f"{lr}|{a}"
        rows.append(f"{lr} & {NM[a]} & {f(L[k]['clean'])} & {f(S[k]['boost'])} & {f(L[k]['boost'])} & {f(L[k]['alie'])} \\\\")
open("manuscript_rev/tab_r9_logit.tex", "w").write("\\begin{tabular}{llcccc}\n\\toprule\nRate & Aggregator & Clean & \\shortstack{Model replacement\\\\(sigmoid)} & \\shortstack{Model replacement\\\\(raw logits)} & ALIE \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
print("tables written")
