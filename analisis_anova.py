#!/usr/bin/env python3
"""
analisis_anova.py
Kode Analisis Statistik Desain Faktorial 3 x 2 (ANOVA Dua Arah):
- Statistik deskriptif per sel dan per faktor
- Uji asumsi residual: Shapiro-Wilk + Q-Q plot, Levene (6 sel)
- Analisis sensitivitas: Transformasi arcsin-akar & Binomial GLM
- ANOVA Faktorial Tipe II + ukuran efek eta-squared, partial eta-squared, R-squared
- Uji lanjut Tukey HSD (teknik prompting)
- Simple effects bahasa di dalam tiap teknik + koreksi Bonferroni + Cohen's d
- Visualisasi 300 dpi (lebar 6,85 cm sesuai spesifikasi artikel):
  * boxplot_sel.png
  * interaction_plot.png
  * qq_plot_residual.png

Penggunaan (sesuai artikel):
  python analisis_anova.py --data hasil/data_hasil_eksperimen.csv --out analisis
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd


ALPHA = 0.05
TEKNIK_ORDER = ["zero-shot", "few-shot", "CoT"]
TEKNIK_LABEL = {"zero-shot": "Zero-shot", "few-shot": "Few-shot", "CoT": "CoT"}
BAHASA_ORDER = ["ID", "EN"]


def interpret_eta_sq(val: float) -> str:
    """Acuan Cohen (1988) untuk eta-squared."""
    if val >= 0.14:
        return "besar"
    elif val >= 0.06:
        return "sedang"
    elif val >= 0.01:
        return "kecil"
    return "sangat kecil"


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Menghitung ukuran efek Cohen's d untuk dua kelompok independen."""
    nx, ny = len(x), len(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    pooled_sd = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    if pooled_sd == 0:
        return 0.0
    return float((np.mean(x) - np.mean(y)) / pooled_sd)


def main():
    parser = argparse.ArgumentParser(description="Analisis ANOVA Faktorial 3 x 2")
    parser.add_argument("--data", required=True, help="Path file CSV data_hasil_eksperimen.csv")
    parser.add_argument("--out", default="analisis", help="Folder output hasil analisis & grafik")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    required_cols = {"teknik_prompting", "bahasa_instruksi", "akurasi"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Dataset harus memiliki kolom: {required_cols}")

    df["teknik_prompting"] = pd.Categorical(
        df["teknik_prompting"], categories=TEKNIK_ORDER, ordered=True
    )
    df["bahasa_instruksi"] = pd.Categorical(
        df["bahasa_instruksi"], categories=BAHASA_ORDER, ordered=True
    )
    df["sel"] = df["teknik_prompting"].astype(str) + "_" + df["bahasa_instruksi"].astype(str)

    # ------------------------------------------------------------------
    # 1. Statistik Deskriptif (Tabel 3)
    # ------------------------------------------------------------------
    desc_sel = (
        df.groupby(["teknik_prompting", "bahasa_instruksi"], observed=False)["akurasi"]
        .agg(n="count", rerata="mean", sd="std", minimum="min", maksimum="max")
        .reset_index()
    )
    desc_sel.to_csv(out_dir / "tabel3_statistik_deskriptif_sel.csv", index=False)

    desc_teknik = (
        df.groupby("teknik_prompting", observed=False)["akurasi"]
        .agg(n="count", rerata="mean", sd="std", minimum="min", maksimum="max")
        .reset_index()
    )
    desc_teknik.to_csv(out_dir / "statistik_deskriptif_teknik.csv", index=False)

    desc_bahasa = (
        df.groupby("bahasa_instruksi", observed=False)["akurasi"]
        .agg(n="count", rerata="mean", sd="std", minimum="min", maksimum="max")
        .reset_index()
    )
    desc_bahasa.to_csv(out_dir / "statistik_deskriptif_bahasa.csv", index=False)

    # ------------------------------------------------------------------
    # 2. Model OLS & ANOVA Faktorial Tipe II (Tabel 5)
    # ------------------------------------------------------------------
    formula = "akurasi ~ C(teknik_prompting) * C(bahasa_instruksi)"
    model = smf.ols(formula, data=df).fit()
    residuals = model.resid

    anova_tbl = anova_lm(model, typ=2).copy()
    ss_total = anova_tbl["sum_sq"].sum()
    ss_resid = anova_tbl.loc["Residual", "sum_sq"]

    anova_tbl["eta_sq"] = anova_tbl["sum_sq"] / ss_total
    anova_tbl["partial_eta_sq"] = anova_tbl["sum_sq"] / (anova_tbl["sum_sq"] + ss_resid)
    anova_tbl.loc["Residual", ["eta_sq", "partial_eta_sq"]] = np.nan
    anova_tbl.to_csv(out_dir / "tabel5_anova_faktorial.csv")

    r_squared = model.rsquared

    # ------------------------------------------------------------------
    # 3. Uji Asumsi Residual (Tabel 4)
    # ------------------------------------------------------------------
    sw_stat, sw_p = stats.shapiro(residuals)
    groups = [
        g["akurasi"].values
        for _, g in df.groupby(["teknik_prompting", "bahasa_instruksi"], observed=False)
    ]
    lev_stat, lev_p = stats.levene(*groups, center="median")

    asumsi_df = pd.DataFrame([
        {
            "Uji": "Shapiro-Wilk (residual)",
            "Statistik": sw_stat,
            "p": sw_p,
            "Keputusan": "Normal (terpenuhi)" if sw_p >= ALPHA else "Tidak normal (dilanggar)",
        },
        {
            "Uji": "Levene (6 sel)",
            "Statistik": lev_stat,
            "p": lev_p,
            "Keputusan": "Homogen (terpenuhi)" if lev_p >= ALPHA else "Tidak homogen (dilanggar)",
        },
    ])
    asumsi_df.to_csv(out_dir / "tabel4_uji_asumsi.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Uji Lanjut Tukey HSD untuk Teknik Prompting (Tabel 6)
    # ------------------------------------------------------------------
    tukey = pairwise_tukeyhsd(
        endog=df["akurasi"], groups=df["teknik_prompting"].astype(str), alpha=ALPHA
    )
    tukey_df = pd.DataFrame(
        data=tukey._results_table.data[1:], columns=tukey._results_table.data[0]
    )
    tukey_df.to_csv(out_dir / "tabel6_tukey_hsd.csv", index=False)

    # ------------------------------------------------------------------
    # 5. Simple Effects Bahasa di dalam tiap Teknik (+ Bonferroni & Cohen's d)
    # ------------------------------------------------------------------
    simple_rows = []
    n_tests = len(TEKNIK_ORDER)
    for tek in TEKNIK_ORDER:
        sub = df[df["teknik_prompting"] == tek]
        id_vals = sub[sub["bahasa_instruksi"] == "ID"]["akurasi"].values
        en_vals = sub[sub["bahasa_instruksi"] == "EN"]["akurasi"].values
        t_stat, p_val = stats.ttest_ind(id_vals, en_vals, equal_var=True)
        p_bonf = min(p_val * n_tests, 1.0)
        d_val = cohens_d(id_vals, en_vals)
        simple_rows.append({
            "teknik_prompting": tek,
            "rerata_ID": np.mean(id_vals),
            "rerata_EN": np.mean(en_vals),
            "selisih_ID_minus_EN": np.mean(id_vals) - np.mean(en_vals),
            "t_stat": t_stat,
            "p_raw": p_val,
            "p_bonferroni": p_bonf,
            "cohens_d": d_val,
            "keputusan": "Signifikan" if p_bonf < ALPHA else "Tidak signifikan",
        })
    simple_df = pd.DataFrame(simple_rows)
    simple_df.to_csv(out_dir / "simple_effects_bahasa_per_teknik.csv", index=False)

    # ------------------------------------------------------------------
    # 6. Analisis Sensitivitas: Transformasi Arcsin-Akar & Binomial GLM
    # ------------------------------------------------------------------
    prop = np.clip(df["akurasi"].values / 100.0, 0.0, 1.0)
    df["arcsin_akurasi"] = np.arcsin(np.sqrt(prop))
    model_arcsin = smf.ols(
        "arcsin_akurasi ~ C(teknik_prompting) * C(bahasa_instruksi)", data=df
    ).fit()
    anova_arcsin = anova_lm(model_arcsin, typ=2)
    anova_arcsin.to_csv(out_dir / "sensitivitas_anova_arcsin.csv")

    if "jumlah_benar" in df.columns and "n_pesan" in df.columns:
        df["jumlah_salah"] = df["n_pesan"] - df["jumlah_benar"]
    else:
        df["jumlah_benar"] = np.round((df["akurasi"] / 100.0) * 40).astype(int)
        df["jumlah_salah"] = 40 - df["jumlah_benar"]

    glm_model = smf.glm(
        formula="jumlah_benar + jumlah_salah ~ C(teknik_prompting) * C(bahasa_instruksi)",
        data=df,
        family=sm.families.Binomial(),
    ).fit()
    with open(out_dir / "sensitivitas_binomial_glm.txt", "w", encoding="utf-8") as f:
        f.write(str(glm_model.summary()))

    # ------------------------------------------------------------------
    # 7. Visualisasi 300 dpi (lebar maks. 6,85 cm = 2,697 inci)
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
    })
    width_in = 6.85 / 2.54  # 2.697 inci

    # Gambar 2: Boxplot per kombinasi perlakuan
    fig, ax = plt.subplots(figsize=(width_in, 2.2), dpi=300)
    cell_labels = []
    cell_data = []
    for tek in TEKNIK_ORDER:
        for bhs in BAHASA_ORDER:
            vals = df[
                (df["teknik_prompting"] == tek) & (df["bahasa_instruksi"] == bhs)
            ]["akurasi"].values
            cell_data.append(vals)
            cell_labels.append(f"{TEKNIK_LABEL[tek]}\n({bhs})")

    bp = ax.boxplot(
        cell_data,
        patch_artist=True,
        widths=0.52,
        medianprops={"color": "#111111", "linewidth": 1.1},
        whiskerprops={"linewidth": 0.8},
        capprops={"linewidth": 0.8},
        flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.7},
    )
    ax.set_xticks(range(1, len(cell_labels) + 1))
    ax.set_xticklabels(cell_labels, fontsize=5.2)

    colors = ["#4C78A8", "#F58518"] * 3
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)

    ax.set_ylabel("Akurasi (%)")
    ax.set_xlabel("Kombinasi Perlakuan")
    ax.grid(axis="y", linestyle="--", alpha=0.4, linewidth=0.5)
    plt.tight_layout(pad=0.4)
    fig.savefig(out_dir / "boxplot_sel.png", dpi=300)
    plt.close(fig)

    # Gambar 3: Interaction Plot (rerata & CI 95%)
    fig, ax = plt.subplots(figsize=(width_in, 2.1), dpi=300)
    x_pos = np.arange(len(TEKNIK_ORDER))
    styles = {
        "ID": {"color": "#1F77B4", "marker": "o", "linestyle": "-", "label": "Indonesia (ID)"},
        "EN": {"color": "#D62728", "marker": "s", "linestyle": "--", "label": "Inggris (EN)"},
    }
    for bhs in BAHASA_ORDER:
        means, cis = [], []
        for tek in TEKNIK_ORDER:
            vals = df[
                (df["teknik_prompting"] == tek) & (df["bahasa_instruksi"] == bhs)
            ]["akurasi"].values
            m = np.mean(vals)
            se = stats.sem(vals)
            ci95 = se * stats.t.ppf(0.975, len(vals) - 1) if len(vals) > 1 else 0.0
            means.append(m)
            cis.append(ci95)
        st = styles[bhs]
        ax.errorbar(
            x_pos,
            means,
            yerr=cis,
            color=st["color"],
            marker=st["marker"],
            linestyle=st["linestyle"],
            markersize=4,
            linewidth=1.2,
            capsize=2.5,
            label=st["label"],
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels([TEKNIK_LABEL[t] for t in TEKNIK_ORDER])
    ax.set_xlabel("Teknik Prompting")
    ax.set_ylabel("Rerata Akurasi (%)")
    ax.grid(axis="y", linestyle="--", alpha=0.4, linewidth=0.5)
    ax.legend(frameon=True, loc="best")
    plt.tight_layout(pad=0.4)
    fig.savefig(out_dir / "interaction_plot.png", dpi=300)
    plt.close(fig)

    # Tambahan: Q-Q Plot Residual
    fig, ax = plt.subplots(figsize=(width_in, 2.1), dpi=300)
    stats.probplot(residuals, dist="norm", plot=ax)
    ax.set_title("Q-Q Plot Residual ANOVA")
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.5)
    plt.tight_layout(pad=0.4)
    fig.savefig(out_dir / "qq_plot_residual.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 8. Ringkasan Lengkap untuk Mengisi [ISI] pada Artikel
    # ------------------------------------------------------------------
    row_A = anova_tbl.loc["C(teknik_prompting)"]
    row_B = anova_tbl.loc["C(bahasa_instruksi)"]
    row_AB = anova_tbl.loc["C(teknik_prompting):C(bahasa_instruksi)"]
    best_row = desc_sel.sort_values("rerata", ascending=False).iloc[0]

    summary_lines = [
        "======================================================================",
        "RINGKASAN HASIL ANALISIS DESAIN FAKTORIAL (UNTUK MENGISI ARTIKEL)",
        "======================================================================",
        f"Jumlah total observasi : {len(df)} unit percobaan",
        f"R-squared model        : {r_squared:.4f}",
        "",
        "--- 1. STATISTIK DESKRIPTIF (TABEL 3) ---",
        desc_sel.to_string(index=False),
        "",
        "--- 2. UJI ASUMSI (TABEL 4) ---",
        asumsi_df.to_string(index=False),
        "",
        "--- 3. ANOVA FAKTORIAL TIPE II (TABEL 5) ---",
        anova_tbl.to_string(),
        "",
        f"Efek A (Teknik) : F({int(row_A['df'])}, {int(anova_tbl.loc['Residual','df'])}) = {row_A['F']:.4f}, p = {row_A['PR(>F)']:.4f}, eta^2 = {row_A['eta_sq']:.4f} ({interpret_eta_sq(row_A['eta_sq'])}), partial_eta^2 = {row_A['partial_eta_sq']:.4f}",
        f"Efek B (Bahasa) : F({int(row_B['df'])}, {int(anova_tbl.loc['Residual','df'])}) = {row_B['F']:.4f}, p = {row_B['PR(>F)']:.4f}, eta^2 = {row_B['eta_sq']:.4f} ({interpret_eta_sq(row_B['eta_sq'])}), partial_eta^2 = {row_B['partial_eta_sq']:.4f}",
        f"Interaksi A x B : F({int(row_AB['df'])}, {int(anova_tbl.loc['Residual','df'])}) = {row_AB['F']:.4f}, p = {row_AB['PR(>F)']:.4f}, eta^2 = {row_AB['eta_sq']:.4f} ({interpret_eta_sq(row_AB['eta_sq'])}), partial_eta^2 = {row_AB['partial_eta_sq']:.4f}",
        "",
        "--- 4. UJI LANJUT TUKEY HSD (TABEL 6) ---",
        tukey_df.to_string(index=False),
        "",
        "--- 5. SIMPLE EFFECTS BAHASA PER TEKNIK (BONFERRONI + COHEN'S D) ---",
        simple_df.to_string(index=False),
        "",
        "--- 6. KOMBINASI TERBAIK ---",
        f"Kombinasi tertinggi : {best_row['teknik_prompting']} + Bahasa {best_row['bahasa_instruksi']} (Rerata = {best_row['rerata']:.2f}%, SD = {best_row['sd']:.2f}%)",
        "",
        "--- 7. SENSITIVITAS ANOVA (TRANSFORMASI ARCSIN-AKAR) ---",
        anova_arcsin.to_string(),
    ]

    ringkasan_text = "\n".join(summary_lines)
    with open(out_dir / "ringkasan_hasil_untuk_artikel.txt", "w", encoding="utf-8") as f:
        f.write(ringkasan_text)

    print(ringkasan_text)
    print(f"\nSemua output analisis & grafik 300 dpi tersimpan di folder: {out_dir}")


if __name__ == "__main__":
    main()
