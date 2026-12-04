"""Text-overlap check: 8-word shingles of the manuscript vs companion papers (PDF text). Output: overlap_check.csv"""
import re, sys, glob, os, csv
try:
    import fitz
    def txt(p): return " ".join(pg.get_text() for pg in fitz.open(p))
except ImportError:
    from pypdf import PdfReader
    def txt(p): return " ".join((pg.extract_text() or "") for pg in PdfReader(p).pages)
norm = lambda t: re.findall(r"[a-z0-9]+", t.lower())
def sh(w, n=8): return {" ".join(w[i:i+n]) for i in range(len(w)-n+1)}
me = norm(txt("manuscript_rev/sn-article.pdf")); S = sh(me)
root = r"E:\Research Papers"; rows = []
dirs = ["TBML-NoiseBench (RAG Benchmark)", "Leakage-Controlled Trade Anomaly Benchmark (TBML GNN, JBD)", "Gaussian Noise Audits on Public Graphs (ICLR-AISTATS)", "Label-Emission Rule and Rare-Class Fate (Recursive Tabular Synthesis)", "AML Benchmark Readiness (AML-ShiftBench)", "Who the Screen Flags - AML False Positives (IEEE Access)", "TBML Macro-Meso-Micro Framework (Bangladesh)", "Triadic Trade-Anomaly Screening (UN Comtrade Mirror)", "Risk-Adjusted Fairness Auditing of Customs Cargo Selection", "When Does Screening Pay (Inspection Budgets and Capacity)", "Post-Clearance Undervaluation Audit Targeting (Paper 1)"]
for d in dirs:
    pdfs = sorted(glob.glob(os.path.join(root, d, "**", "*.pdf"), recursive=True), key=lambda p: -os.path.getmtime(p))[:4]
    for p in pdfs:
        try: T = sh(norm(txt(p)))
        except Exception as e: rows.append((d, os.path.basename(p), "ERR", str(e)[:60])); continue
        k = len(S & T); rows.append((d, os.path.basename(p), k, f"{100*k/len(S):.2f}%"))
        print(rows[-1], flush=True)
csv.writer(open("overlap_check.csv", "w", newline="", encoding="utf-8")).writerows([("folder", "file", "shared_8grams", "pct_of_manuscript")] + rows)
print("manuscript 8-grams:", len(S))
