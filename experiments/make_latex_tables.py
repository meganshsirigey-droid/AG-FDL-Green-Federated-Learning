"""Write the IEEE paper's result tables straight from the summary CSVs (no hand-copied numbers).

    python experiments/make_latex_tables.py   ->  report/ieee/gen/table_cifar10.tex, table_femnist.tex
"""
from __future__ import annotations

import pandas as pd

from _path import ROOT

SHORT = {
    "E1_fedavg": "FedAvg (baseline)",
    "E7_fuzzy": "Fuzzy scheduling",
    "E2_greedy": "Greedy scheduling",
    "E8_ea_only": "Energy-adaptive aggr.",
    "E4_compression": "Compression",
    "E3_greedy_ea": "Greedy + energy-adaptive",
    "E5_full_greedy": "Full AG-FDL (greedy)",
    "E6_full_fuzzy": "Full AG-FDL (fuzzy)",
    "E9_fuzzy_comp": "\\textbf{Fuzzy + compression}",
    "E10_ga_fuzzy": "GA-fuzzy scheduling",
    "E11_ga_fuzzy_comp": "\\textbf{GA-fuzzy + compression}",
}
ROWS = ["E1_fedavg", "E7_fuzzy", "E10_ga_fuzzy", "E2_greedy", "E8_ea_only", "E4_compression",
        "E3_greedy_ea", "E5_full_greedy", "E6_full_fuzzy", "E9_fuzzy_comp", "E11_ga_fuzzy_comp"]


def sign(v: float, fmt: str) -> str:
    s = format(v, fmt)
    return s if s.startswith("-") or float(s) == 0 else "+" + s


def table(ds: str, tdir: str, caption: str, label: str) -> str:
    s = pd.read_csv(ROOT / "results" / tdir / "summary.csv").set_index("experiment")
    lines = [
        "\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
        "\\begin{tabular}{lrrrrrrrr}", "\\toprule",
        "Configuration & Accuracy (\\%) & $\\Delta$acc & Energy (kWh) & \\cotwo{} (g) & $\\Delta$\\cotwo{} & "
        "Comm.\\ (MB) & Mean CI & Jain \\\\", "\\midrule"]
    for e in [r for r in ROWS if r in s.index]:
        r = s.loc[e]
        lines.append(
            f"{SHORT[e]} & {r.final_accuracy_last3_mean:.2f} $\\pm$ {r.final_accuracy_last3_std:.2f} & "
            f"{sign(r.acc_change_pts, '.2f')} & {r.total_kwh_mean:.4f} & "
            f"{r.total_co2_g_mean:.2f} $\\pm$ {r.total_co2_g_std:.2f} & {sign(r.co2_change_pct, '.1f')}\\% & "
            f"{r.total_mb_mean:,.0f} & {r.mean_ci_selected_mean:.0f} & {r.jain_index_mean:.2f} \\\\")
        if e in ("E1_fedavg", "E8_ea_only"):
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    out = ROOT / "report" / "ieee" / "gen" / f"table_{ds}.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return str(out)


def main() -> None:
    print(table("cifar10", "tables", "CIFAR-10 results (test set, mean $\\pm$ std over 3 seeds; "
                "$\\Delta$ relative to FedAvg; CI = mean carbon intensity of selected clients in "
                "gCO\\textsubscript{2}/kWh).", "tab:cifar"))
    if (ROOT / "results" / "tables_femnist" / "summary.csv").exists():
        print(table("femnist", "tables_femnist", "FEMNIST results (3,597 writers, 100 online and "
                    "10 selected per round, 200 rounds; test set, mean $\\pm$ std over 3 seeds).",
                    "tab:femnist"))


if __name__ == "__main__":
    main()
