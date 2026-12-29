#!/usr/bin/env python3
"""Maternal, fetal and infant mortality in South Korea, 2009-2025 (Statistics Korea MDIS microdata).

Set MDIS_DIR to the folder holding the merged parquet files and OUT_DIR to an output folder.
"""
import sys, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression, Ridge
import statsmodels.api as sm

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats_utils import (
    wild_cluster_bootstrap_wls,
    cinelli_hazlett_and_oster,
    multilevel_icc_mor,
)

import os
OUT = Path(os.environ.get("OUT_DIR", "outputs"))
OUT.mkdir(parents=True, exist_ok=True)
ROOT = Path(os.environ["MDIS_DIR"])


def age_bin_m(s):
    a = pd.to_numeric(s, errors="coerce")
    return np.select(
        [(a >= 12) & (a < 30), (a >= 30) & (a < 35), (a >= 35) & (a < 40), (a >= 40) & (a < 60)],
        ["<30", "30-34", "35-39", "40+"], default="Unknown"
    )


def plur_bin(s):
    p = pd.to_numeric(s, errors="coerce")
    return np.select([p == 1, p.isin([2, 3, 4])], ["Singleton", "Multiple"], default="Unknown")


def kitagawa(df_early, df_late, strata_col, num_col, den_col, scale=1000.0):
    """Exact Kitagawa (1955) decomposition of crude rate change into Rate + Composition effects."""
    g1 = df_early.groupby(strata_col)[[num_col, den_col]].sum()
    g2 = df_late.groupby(strata_col)[[num_col, den_col]].sum()
    idx = sorted(set(g1.index) & set(g2.index))
    g1, g2 = g1.loc[idx], g2.loc[idx]
    p1 = g1[den_col] / g1[den_col].sum()
    p2 = g2[den_col] / g2[den_col].sum()
    r1 = (g1[num_col] / g1[den_col]) * scale
    r2 = (g2[num_col] / g2[den_col]) * scale
    crude1 = float((g1[num_col].sum() / g1[den_col].sum()) * scale)
    crude2 = float((g2[num_col].sum() / g2[den_col].sum()) * scale)
    rate_eff = float(np.sum(0.5 * (p1 + p2) * (r2 - r1)))
    comp_eff = float(np.sum(0.5 * (r1 + r2) * (p2 - p1)))
    assert abs((rate_eff + comp_eff) - (crude2 - crude1)) < 1e-6
    return {
        "crude_early": round(crude1, 4), "crude_late": round(crude2, 4),
        "total_change": round(crude2 - crude1, 4),
        "rate_effect": round(rate_eff, 4), "composition_effect": round(comp_eff, 4),
        "strata_detail": [
            {"stratum": str(k), "share_early_pct": round(float(p1[k] * 100), 2),
             "share_late_pct": round(float(p2[k] * 100), 2),
             "rate_early": round(float(r1[k]), 3), "rate_late": round(float(r2[k]), 3)}
            for k in idx
        ]
    }


def main():
    print("Loading 2009–2025 Maternal, Fetal, Infant supplementary death files + 6.08M live births...")
    mat = pd.read_parquet(ROOT / "보건/사망원인보완조사/사망원인보완조사_모성사망(시계열보정후).parquet")
    inf = pd.read_parquet(ROOT / "보건/사망원인보완조사/사망원인보완조사_영아사망(시계열보정후).parquet")
    fet = pd.read_parquet(ROOT / "보건/사망원인보완조사/사망원인보완조사_태아사망(시계열보정후).parquet")
    bir = pd.read_parquet(
        ROOT / "인구/인구동향조사/인구동향조사_출생_연간자료_A형.parquet",
        columns=["연도", "출생자주소지_행정구역시도코드", "모_각세연령(결측값999_포함)",
                 "임신주수(결측값0포함)", "다태아분류코드", "체중(결측값0포함)", "모_교육정도코드"]
    )
    bir = bir[(bir["연도"] >= 2009) & (bir["연도"] <= 2025)].copy()
    bir["year"] = bir["연도"].astype(int)
    bir["prov"] = pd.to_numeric(bir["출생자주소지_행정구역시도코드"], errors="coerce")
    bir["m_age"] = pd.to_numeric(bir["모_각세연령(결측값999_포함)"], errors="coerce")
    bir["gest"] = pd.to_numeric(bir["임신주수(결측값0포함)"], errors="coerce")
    bir["plur"] = plur_bin(bir["다태아분류코드"])
    bir["age_g"] = age_bin_m(bir["m_age"])
    bir["bw"] = pd.to_numeric(bir["체중(결측값0포함)"], errors="coerce")

    mat["year"] = pd.to_numeric(mat["연도"], errors="coerce").astype(int)
    mat["prov"] = pd.to_numeric(mat["주소행정구역시도코드"], errors="coerce")
    mat["m_age"] = pd.to_numeric(mat["모_사망연령"], errors="coerce")
    mat["age_g"] = age_bin_m(mat["m_age"])
    mat["icd3"] = mat["사망원인1코드"].fillna("").astype(str).str.strip().str.upper().str[:3]

    inf["year"] = pd.to_numeric(inf["연도"], errors="coerce").astype(int)
    inf["prov"] = pd.to_numeric(inf["주소행정구역시도코드"], errors="coerce")
    inf["days"] = pd.to_numeric(inf["생존기간"], errors="coerce")
    inf["gest"] = pd.to_numeric(inf["임신주수"], errors="coerce")
    inf["bw"] = pd.to_numeric(inf["출생_체중량"], errors="coerce")
    inf["m_age"] = pd.to_numeric(inf["모_연령"], errors="coerce")
    inf["age_g"] = age_bin_m(inf["m_age"])
    inf["plur"] = plur_bin(inf["다태아구분코드"])
    inf["prenatal"] = pd.to_numeric(inf["산전관리여부"], errors="coerce")
    inf["icd3"] = inf["사망원인1코드"].fillna("").astype(str).str.strip().str.upper().str[:3]
    inf["period_cat"] = np.select(
        [inf["days"] <= 6, (inf["days"] >= 7) & (inf["days"] <= 27), inf["days"] >= 28],
        ["Early_Neonatal_0_6d", "Late_Neonatal_7_27d", "Post_Neonatal_28_364d"], default="Unknown"
    )

    fet["year"] = pd.to_numeric(fet["연도"], errors="coerce").astype(int)
    fet["prov"] = pd.to_numeric(fet["주소행정구역시도코드"], errors="coerce")
    fet["gest"] = pd.to_numeric(fet["임신주수"], errors="coerce")
    fet["m_age"] = pd.to_numeric(fet["모_연령(결측값999_포함)"], errors="coerce")
    fet["age_g"] = age_bin_m(fet["m_age"])
    fet["plur"] = plur_bin(fet["다태아구분코드"])
    fet["prenatal"] = pd.to_numeric(fet["산전관리여부"], errors="coerce")
    fet["timing"] = pd.to_numeric(fet["사망발생시점코드"], errors="coerce")

    # Classify maternal death causes
    mat["mat_cause"] = np.select(
        [
            mat["icd3"].isin(["O88"]),
            mat["icd3"].isin(["O72", "O67", "O44", "O45", "O46", "O71"]),
            mat["icd3"].isin(["O10", "O11", "O13", "O14", "O15", "O16"]),
            mat["icd3"].isin(["O85", "O86", "O23", "O41"]),
            mat["icd3"].isin(["O98", "O99"]),
            mat["icd3"].str.startswith("O0"),
        ],
        ["Obstetric_Embolism", "Hemorrhage_Trauma", "Hypertensive_Disorders",
         "Obstetric_Sepsis", "Indirect_Maternal", "Abortive_Ectopic"],
        default="Other_Direct_Unspecified"
    )

    # -------------------------------------------------------------------------
    # DESIGN 1: 17-Year Annual National Surveillance (2009–2025)
    # -------------------------------------------------------------------------
    years = list(range(2009, 2026))
    ann_rows = []
    for yr in years:
        b_y = bir[bir["year"] == yr]
        m_y = mat[mat["year"] == yr]
        i_y = inf[inf["year"] == yr]
        f_y = fet[fet["year"] == yr]
        lb = len(b_y)
        sb22 = int((f_y["gest"] >= 22).sum())
        sb28 = int((f_y["gest"] >= 28).sum())
        en = int((i_y["days"] <= 6).sum())
        ln = int(((i_y["days"] >= 7) & (i_y["days"] <= 27)).sum())
        pn = int((i_y["days"] >= 28).sum())
        tot_i = len(i_y)
        tot_m = len(m_y)
        ann_rows.append({
            "year": yr, "live_births": lb,
            "maternal_deaths": tot_m, "mmr_100k": round(tot_m / lb * 100000, 2),
            "sb22_n": sb22, "sb22_rate": round(sb22 / (lb + sb22) * 1000, 3),
            "sb28_n": sb28, "sb28_rate": round(sb28 / (lb + sb28) * 1000, 3),
            "infant_deaths": tot_i, "imr_1000": round(tot_i / lb * 1000, 3),
            "en_rate": round(en / lb * 1000, 3),
            "ln_rate": round(ln / lb * 1000, 3),
            "pn_rate": round(pn / lb * 1000, 3),
            "perinatal_who_rate": round((sb28 + en) / (lb + sb28) * 1000, 3),
            "ama35_pct": round(float(((b_y["m_age"] >= 35) & (b_y["m_age"] < 60)).mean() * 100), 2),
            "ama40_pct": round(float(((b_y["m_age"] >= 40) & (b_y["m_age"] < 60)).mean() * 100), 2),
            "multiple_pct": round(float((b_y["plur"] == "Multiple").mean() * 100), 2),
            "preterm_pct": round(float(((b_y["gest"] >= 20) & (b_y["gest"] < 37)).mean() * 100), 2),
            "mean_m_age": round(float(b_y.loc[(b_y["m_age"] >= 12) & (b_y["m_age"] < 60), "m_age"].mean()), 2),
        })
    ann_df = pd.DataFrame(ann_rows)
    ann_df.to_csv(OUT / "annual_perinatal_maternal_2009_2025.csv", index=False)
    print("\n--- 17-Year Surveillance Highlights ---")
    print(ann_df[ann_df["year"].isin([2009, 2012, 2015, 2019, 2022, 2025])][
        ["year", "live_births", "mmr_100k", "sb28_rate", "sb22_rate", "imr_1000", "perinatal_who_rate", "ama35_pct", "multiple_pct", "preterm_pct"]
    ].to_string(index=False))

    # Maternal mortality by age & cause (pooled 2009-2025)
    b_age = bir[bir["age_g"] != "Unknown"].groupby("age_g").size()
    m_age = mat[mat["age_g"] != "Unknown"].groupby("age_g").size()
    mmr_age = pd.DataFrame({"live_births": b_age, "maternal_deaths": m_age}).fillna(0)
    mmr_age["mmr_100k"] = (mmr_age["maternal_deaths"] / mmr_age["live_births"] * 100000).round(2)
    mmr_age["rr_vs_lt30"] = (mmr_age["mmr_100k"] / mmr_age.loc["<30", "mmr_100k"]).round(2)
    mmr_age.to_csv(OUT / "mmr_by_maternal_age.csv")
    mat_causes = mat["mat_cause"].value_counts().reset_index()
    mat_causes.columns = ["cause", "n"]
    mat_causes["pct"] = (mat_causes["n"] / len(mat) * 100).round(2)
    mat_causes.to_csv(OUT / "maternal_causes_2009_2025.csv", index=False)
    print("\n--- MMR by Maternal Age (2009–2025 Pooled) ---")
    print(mmr_age.to_string())
    print("\n--- Maternal Death Causes ---")
    print(mat_causes.to_string(index=False))

    # -------------------------------------------------------------------------
    # DESIGN 2: Exact Kitagawa (1955) Rate-vs-Composition Decomposition (2009–11 vs 2023–25)
    # -------------------------------------------------------------------------
    def build_kit_cells(y_lo, y_hi):
        bb = bir[(bir["year"] >= y_lo) & (bir["year"] <= y_hi) & (bir["age_g"] != "Unknown") & (bir["plur"] != "Unknown")]
        ii = inf[(inf["year"] >= y_lo) & (inf["year"] <= y_hi) & (inf["age_g"] != "Unknown") & (inf["plur"] != "Unknown")]
        ff22 = fet[(fet["year"] >= y_lo) & (fet["year"] <= y_hi) & (fet["gest"] >= 22) & (fet["age_g"] != "Unknown") & (fet["plur"] != "Unknown")]
        ff28 = fet[(fet["year"] >= y_lo) & (fet["year"] <= y_hi) & (fet["gest"] >= 28) & (fet["age_g"] != "Unknown") & (fet["plur"] != "Unknown")]
        mm = mat[(mat["year"] >= y_lo) & (mat["year"] <= y_hi) & (mat["age_g"] != "Unknown")]

        c_b = bb.groupby(["age_g", "plur"]).size().rename("lb")
        c_i = ii.groupby(["age_g", "plur"]).size().rename("inf_d")
        c_f22 = ff22.groupby(["age_g", "plur"]).size().rename("sb22_d")
        c_f28 = ff28.groupby(["age_g", "plur"]).size().rename("sb28_d")
        cell = pd.concat([c_b, c_i, c_f22, c_f28], axis=1).fillna(0).reset_index()
        cell["stratum"] = cell["age_g"] + "_" + cell["plur"]
        cell["tb22"] = cell["lb"] + cell["sb22_d"]
        cell["tb28"] = cell["lb"] + cell["sb28_d"]

        # Age-only cells for MMR
        m_cell = pd.concat([bb.groupby("age_g").size().rename("lb"), mm.groupby("age_g").size().rename("mat_d")], axis=1).fillna(0).reset_index()
        return cell, m_cell

    c_early, m_early = build_kit_cells(2009, 2011)
    c_late, m_late = build_kit_cells(2023, 2025)

    kit_imr = kitagawa(c_early, c_late, "stratum", "inf_d", "lb", scale=1000.0)
    kit_sb22 = kitagawa(c_early, c_late, "stratum", "sb22_d", "tb22", scale=1000.0)
    kit_sb28 = kitagawa(c_early, c_late, "stratum", "sb28_d", "tb28", scale=1000.0)
    kit_mmr = kitagawa(m_early, m_late, "age_g", "mat_d", "lb", scale=100000.0)
    print("\n--- Exact Kitagawa (1955) Decompositions (2009–2011 -> 2023–2025) ---")
    for nm, kd in [("IMR (per 1k)", kit_imr), ("SB>=22w (per 1k)", kit_sb22), ("SB>=28w (per 1k)", kit_sb28), ("MMR (per 100k)", kit_mmr)]:
        print(f"  {nm:18s}: {kd['crude_early']:.3f} -> {kd['crude_late']:.3f} (Δ={kd['total_change']:+.3f}) | Rate={kd['rate_effect']:+.3f} | Comp={kd['composition_effect']:+.3f}")

    # -------------------------------------------------------------------------
    # DESIGN 3: Gestational-Age Fetuses-at-Risk (FAR) Survival & gestational-week hazards (22–42w)
    # -------------------------------------------------------------------------
    # Use pooled 2009-2025 valid gestational age 22..42w
    b_far = bir[(bir["gest"] >= 22) & (bir["gest"] <= 42) & (bir["plur"] != "Unknown")].copy()
    f_far = fet[(fet["gest"] >= 22) & (fet["gest"] <= 42) & (fet["plur"] != "Unknown")].copy()
    i_far = inf[(inf["gest"] >= 22) & (inf["gest"] <= 42) & (inf["days"] <= 27) & (inf["plur"] != "Unknown")].copy()

    far_rows = []
    for grp_name, b_sub, f_sub, i_sub in [
        ("Singleton", b_far[b_far["plur"] == "Singleton"], f_far[f_far["plur"] == "Singleton"], i_far[i_far["plur"] == "Singleton"]),
        ("Multiple", b_far[b_far["plur"] == "Multiple"], f_far[f_far["plur"] == "Multiple"], i_far[i_far["plur"] == "Multiple"]),
        ("Age_<35", b_far[(b_far["m_age"] >= 12) & (b_far["m_age"] < 35)], f_far[(f_far["m_age"] >= 12) & (f_far["m_age"] < 35)], i_far[(i_far["m_age"] >= 12) & (i_far["m_age"] < 35)]),
        ("Age_35_39", b_far[(b_far["m_age"] >= 35) & (b_far["m_age"] < 40)], f_far[(f_far["m_age"] >= 35) & (f_far["m_age"] < 40)], i_far[(i_far["m_age"] >= 35) & (i_far["m_age"] < 40)]),
        ("Age_40plus", b_far[(b_far["m_age"] >= 40) & (b_far["m_age"] < 60)], f_far[(f_far["m_age"] >= 40) & (f_far["m_age"] < 60)], i_far[(i_far["m_age"] >= 40) & (i_far["m_age"] < 60)]),
    ]:
        lb_w = b_sub.groupby("gest").size().reindex(range(22, 43), fill_value=0)
        sb_w = f_sub.groupby("gest").size().reindex(range(22, 43), fill_value=0)
        nn_w = i_sub.groupby("gest").size().reindex(range(22, 43), fill_value=0)
        tot_w = lb_w + sb_w
        # Ongoing fetuses at risk at start of week w = sum_{u >= w} (lb_u + sb_u)
        far_w = tot_w.iloc[::-1].cumsum().iloc[::-1]
        for w in range(22, 43):
            far_val = int(far_w.loc[w])
            lb_val = int(lb_w.loc[w])
            sb_val = int(sb_w.loc[w])
            nn_val = int(nn_w.loc[w])
            if far_val < 50 or lb_val < 20:
                continue
            h_sb = sb_val / far_val * 1000.0
            h_nn = nn_val / lb_val * 1000.0
            # Composite expectant-management risk over next 1 week vs immediate delivery at week w
            far_rows.append({
                "group": grp_name, "week": w, "far_n": far_val, "lb_n": lb_val, "sb_n": sb_val, "nn_n": nn_val,
                "h_sb_per1k_far": round(h_sb, 4),
                "h_nn_per1k_lb": round(h_nn, 4),
                "crossover_diff": round(h_sb - h_nn, 4),
            })
    far_df = pd.DataFrame(far_rows)
    far_df.to_csv(OUT / "far_gestational_hazards_22_42w.csv", index=False)
    print("\n--- Fetuses-at-Risk (FAR) Key Weeks (34–41w): Singleton vs Multiple ---")
    print(far_df[(far_df["group"].isin(["Singleton", "Multiple"])) & (far_df["week"].between(34, 41))][
        ["group", "week", "lb_n", "sb_n", "nn_n", "h_sb_per1k_far", "h_nn_per1k_lb"]
    ].to_string(index=False))

    # -------------------------------------------------------------------------
    # DESIGN 4: 5-Fold DR-AIPW (Prenatal Care Absence & Plurality on Early Neonatal Death 0–6d & Intrapartum/Preterm Stillbirth)
    # + 17-Province Perinatal Panel WCB (B=999) + Multilevel MOR
    # -------------------------------------------------------------------------
    def run_dr_aipw(data, treat_col, y_col, cov_cols, n_splits=5):
        X = pd.get_dummies(data[cov_cols], drop_first=True, dtype=float).values
        T = data[treat_col].values.astype(float)
        Y = data[y_col].values.astype(float)
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        e_hat, mu0, mu1 = np.zeros(len(Y)), np.zeros(len(Y)), np.zeros(len(Y))
        for tr, te in kf.split(X):
            ps = LogisticRegression(max_iter=300, C=1.0).fit(X[tr], T[tr])
            e_hat[te] = np.clip(ps.predict_proba(X[te])[:, 1], 0.02, 0.98)
            mu0[te] = Ridge(alpha=1.0).fit(X[tr][T[tr] == 0], Y[tr][T[tr] == 0]).predict(X[te])
            mu1[te] = Ridge(alpha=1.0).fit(X[tr][T[tr] == 1], Y[tr][T[tr] == 1]).predict(X[te])
        psi = (mu1 - mu0) + T * (Y - mu1) / e_hat - (1.0 - T) * (Y - mu0) / (1.0 - e_hat)
        ate = float(psi.mean())
        se = float(psi.std(ddof=1) / np.sqrt(len(psi)))
        short = sm.OLS(Y, sm.add_constant(T)).fit()
        long_m = sm.OLS(Y, sm.add_constant(np.column_stack([T, X]))).fit()
        sens = cinelli_hazlett_and_oster(
            beta_short=float(short.params[1]), r2_short=float(short.rsquared),
            beta_long=float(long_m.params[1]), r2_long=float(long_m.rsquared),
            se_long=float(long_m.bse[1]), df_resid=int(long_m.df_resid), sd_y=float(Y.std(ddof=1))
        )
        return {
            "n": len(Y), "ate_pp": round(ate * 100, 3), "se_pp": round(se * 100, 3),
            "ci_lo_pp": round((ate - 1.96 * se) * 100, 3), "ci_hi_pp": round((ate + 1.96 * se) * 100, 3),
            "oster_delta": round(float(sens["oster_delta"]), 3),
            "rv_q1_pct": round(float(sens["rv_q1_pct"]), 2),
            "e_value": round(float(sens["e_value"]), 3),
        }

    # A) Among Infant Deaths with valid prenatal care (1=Yes, 2=No), effect of No Prenatal Care on Early Neonatal Death (0-6d) & Preterm (<37w)
    inf_v = inf[inf["prenatal"].isin([1, 2]) & (inf["age_g"] != "Unknown") & (inf["plur"] != "Unknown") & inf["prov"].notna()].copy()
    inf_v["no_prenatal"] = (inf_v["prenatal"] == 2).astype(int)
    inf_v["early_nn"] = (inf_v["days"] <= 6).astype(int)
    inf_v["preterm"] = ((inf_v["gest"] >= 20) & (inf_v["gest"] < 37)).astype(int)
    inf_v["mult"] = (inf_v["plur"] == "Multiple").astype(int)
    inf_v["yr_s"] = inf_v["year"].astype(str)
    inf_v["pr_s"] = inf_v["prov"].astype(int).astype(str)

    dr_nopre_preterm = run_dr_aipw(inf_v, "no_prenatal", "preterm", ["age_g", "mult", "yr_s", "pr_s"])
    dr_mult_earlynn = run_dr_aipw(inf_v, "mult", "early_nn", ["age_g", "no_prenatal", "yr_s", "pr_s"])

    # B) Among Stillbirths (>=22w) with valid prenatal care, effect of No Prenatal Care on Late Stillbirth (>=28w) / Intrapartum Timing
    fet_v = fet[(fet["gest"] >= 22) & fet["prenatal"].isin([1, 2]) & fet["timing"].isin([1, 2]) & (fet["age_g"] != "Unknown") & (fet["plur"] != "Unknown") & fet["prov"].notna()].copy()
    fet_v["no_prenatal"] = (fet_v["prenatal"] == 2).astype(int)
    fet_v["late_sb28"] = (fet_v["gest"] >= 28).astype(int)
    fet_v["mult"] = (fet_v["plur"] == "Multiple").astype(int)
    fet_v["yr_s"] = fet_v["year"].astype(str)
    fet_v["pr_s"] = fet_v["prov"].astype(int).astype(str)
    dr_fet_nopre_late = run_dr_aipw(fet_v, "no_prenatal", "late_sb28", ["age_g", "mult", "yr_s", "pr_s"])

    # C) 17-Province Perinatal Mortality Panel (2009–2025) & WCB Capital-Region Advantage
    prov_b = bir[bir["prov"].notna()].groupby(["year", "prov"]).size().rename("lb")
    prov_sb28 = fet[(fet["gest"] >= 28) & fet["prov"].notna()].groupby(["year", "prov"]).size().rename("sb28")
    prov_en = inf[(inf["days"] <= 6) & inf["prov"].notna()].groupby(["year", "prov"]).size().rename("en")
    prov_imr = inf[inf["prov"].notna()].groupby(["year", "prov"]).size().rename("inf_d")
    ppan = pd.concat([prov_b, prov_sb28, prov_en, prov_imr], axis=1).fillna(0).reset_index()
    ppan = ppan[ppan["lb"] >= 500].copy()
    ppan["peri_rate"] = (ppan["sb28"] + ppan["en"]) / (ppan["lb"] + ppan["sb28"]) * 1000.0
    ppan["imr_rate"] = ppan["inf_d"] / ppan["lb"] * 1000.0
    ppan["is_cap"] = ppan["prov"].isin([11, 23, 31]).astype(int)
    ppan.to_csv(OUT / "provincial_perinatal_panel_2009_2025.csv", index=False)

    yr_d = pd.get_dummies(ppan["year"], prefix="y", drop_first=True, dtype=float)
    X_p = np.column_stack([np.ones(len(ppan)), ppan["is_cap"].values, yr_d.values])
    wcb_peri = wild_cluster_bootstrap_wls(ppan["peri_rate"].values, X_p, treat_idx=1, clusters=ppan["prov"].values, weights=ppan["lb"].values, B=999, seed=42)
    wcb_imr = wild_cluster_bootstrap_wls(ppan["imr_rate"].values, X_p, treat_idx=1, clusters=ppan["prov"].values, weights=ppan["lb"].values, B=999, seed=43)

    ml_earlynn = multilevel_icc_mor(inf_v["early_nn"].values, inf_v["prov"].astype(int).values, binary=True)
    ml_late_sb = multilevel_icc_mor(fet_v["late_sb28"].values, fet_v["prov"].astype(int).values, binary=True)

    print("\n--- DR-AIPW, WCB, & 17-Province Multilevel MOR ---")
    print("  No Prenatal -> Preterm Infant Death:", dr_nopre_preterm)
    print("  Multiple -> Early Neonatal (0-6d) Share:", dr_mult_earlynn)
    print("  No Prenatal -> Late Stillbirth (>=28w):", dr_fet_nopre_late)
    print("  WCB Capital-Region Perinatal Rate:", wcb_peri)
    print("  WCB Capital-Region IMR:", wcb_imr)
    print("  17-Prov MOR Early Neonatal:", ml_earlynn)
    print("  17-Prov MOR Late Stillbirth:", ml_late_sb)

    # Save master JSON
    summary = {
        "paper_id": "W2-P2-2",
        "target_journal": None,
        "counts": {
            "live_births_2009_2025": int(len(bir)),
            "maternal_deaths": int(len(mat)),
            "infant_deaths": int(len(inf)),
            "fetal_deaths_all16plus": int(len(fet)),
            "stillbirths_22plus": int((fet["gest"] >= 22).sum()),
            "stillbirths_28plus": int((fet["gest"] >= 28).sum()),
            "total_deaths_3files": int(len(mat) + len(inf) + len(fet)),
        },
        "kitagawa": {
            "imr": kit_imr, "sb22": kit_sb22, "sb28": kit_sb28, "mmr": kit_mmr,
        },
        "dr_aipw": {
            "no_prenatal_preterm_infant": dr_nopre_preterm,
            "multiple_early_neonatal": dr_mult_earlynn,
            "no_prenatal_late_stillbirth": dr_fet_nopre_late,
        },
        "wcb_provincial": {
            "perinatal_capital_diff": {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v) for k, v in wcb_peri.items()},
            "imr_capital_diff": {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v) for k, v in wcb_imr.items()},
        },
        "multilevel_17prov": {
            "early_neonatal": {k: (round(float(v), 5) if isinstance(v, (int, float, np.floating)) else v) for k, v in ml_earlynn.items()},
            "late_stillbirth": {k: (round(float(v), 5) if isinstance(v, (int, float, np.floating)) else v) for k, v in ml_late_sb.items()},
        }
    }
    with open(OUT / "master_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("Saved W2-P2-2 master_results.json cleanly!")


if __name__ == "__main__":
    main()
