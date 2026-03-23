"""
March Machine Learning Mania 2026 — Full Pipeline (vectorized, CPU)
====================================================================
Separate Men's / Women's LightGBM models with rich feature engineering.
LightGBM uses CPU only (`n_jobs=-1`); dataset size does not need a GPU.

Team profiles for inference use Season == PREDICTION_SEASON, built from
M/W RegularSeason* results (Kaggle data through ~Feb 4 of the current year).
If those CSVs lack that season, predictions fall back to 0.5 for missing teams.
"""

import warnings
warnings.filterwarnings("ignore")
import os
os.environ["PYTHONUNBUFFERED"] = "1"

import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path

_print = print
def print(*a, **kw):
    kw.setdefault("flush", True)
    _print(*a, **kw)

t0 = time.time()
DATA = Path("/home/elakkiya.r/mml/data")
CLIP_LO, CLIP_HI = 0.05, 0.95
# Must match submission IDs (e.g. 2026_1101_1102) and regular-season files.
PREDICTION_SEASON = 2026

def elapsed():
    return f"[{time.time()-t0:.1f}s]"

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD RAW DATA
# ─────────────────────────────────────────────────────────────────────────────

def load(name):
    return pd.read_csv(DATA / name)

print(f"{elapsed()} Loading data …")
m_seeds       = load("MNCAATourneySeeds.csv")
w_seeds       = load("WNCAATourneySeeds.csv")
m_reg_detail  = load("MRegularSeasonDetailedResults.csv")
w_reg_detail  = load("WRegularSeasonDetailedResults.csv")
m_reg_compact = load("MRegularSeasonCompactResults.csv")
w_reg_compact = load("WRegularSeasonCompactResults.csv")
m_tourney     = load("MNCAATourneyCompactResults.csv")
w_tourney     = load("WNCAATourneyCompactResults.csv")
massey        = load("MMasseyOrdinals.csv")
sample_sub    = load("SampleSubmissionStage2.csv")
print(f"{elapsed()} Loaded. Submission rows: {len(sample_sub)}")

# Inference profiles require current-season regular-season games in the release.
assert (m_reg_detail["Season"] == PREDICTION_SEASON).any(), (
    f"MRegularSeasonDetailedResults.csv must contain Season {PREDICTION_SEASON} "
    "(competition data through ~Feb 4)."
)
assert (w_reg_detail["Season"] == PREDICTION_SEASON).any(), (
    f"WRegularSeasonDetailedResults.csv must contain Season {PREDICTION_SEASON}."
)
assert (m_reg_compact["Season"] == PREDICTION_SEASON).any(), (
    f"MRegularSeasonCompactResults.csv must contain Season {PREDICTION_SEASON}."
)
assert (w_reg_compact["Season"] == PREDICTION_SEASON).any(), (
    f"WRegularSeasonCompactResults.csv must contain Season {PREDICTION_SEASON}."
)
m_games_2026 = int((m_reg_detail["Season"] == PREDICTION_SEASON).sum())
w_games_2026 = int((w_reg_detail["Season"] == PREDICTION_SEASON).sum())
print(
    f"{elapsed()} {PREDICTION_SEASON} regular-season games in detailed results: "
    f"men {m_games_2026}, women {w_games_2026}"
)

# ─────────────────────────────────────────────────────────────────────────────
# 2. SEED PARSING
# ─────────────────────────────────────────────────────────────────────────────

for df in [m_seeds, w_seeds]:
    df["SeedNum"] = df["Seed"].str[1:3].astype(int)

seeds = pd.concat([m_seeds[["Season","TeamID","SeedNum"]],
                    w_seeds[["Season","TeamID","SeedNum"]]], ignore_index=True)

# ─────────────────────────────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING — TEAM SEASON PROFILES (fully vectorized)
# ─────────────────────────────────────────────────────────────────────────────

STAT_COLS = ["FGM","FGA","FGM3","FGA3","FTM","FTA","OR","DR","Ast","TO","Stl","Blk","PF"]

def build_team_profiles(reg_detail, reg_compact):
    """Vectorized per-(Season, TeamID) profile builder."""

    # ---- flatten detailed results: winner rows + loser rows ----
    w_rows = reg_detail[["Season","DayNum"]].copy()
    w_rows["TeamID"] = reg_detail["WTeamID"]
    w_rows["Score"]  = reg_detail["WScore"]
    w_rows["OppScore"] = reg_detail["LScore"]
    for c in STAT_COLS:
        w_rows[c] = reg_detail[f"W{c}"]
    w_rows["opp_FGM"]  = reg_detail["LFGM"];  w_rows["opp_FGA"]  = reg_detail["LFGA"]
    w_rows["opp_FGM3"] = reg_detail["LFGM3"]; w_rows["opp_FGA3"] = reg_detail["LFGA3"]
    w_rows["opp_OR"]   = reg_detail["LOR"];    w_rows["opp_DR"]   = reg_detail["LDR"]
    w_rows["opp_TO"]   = reg_detail["LTO"]

    l_rows = reg_detail[["Season","DayNum"]].copy()
    l_rows["TeamID"] = reg_detail["LTeamID"]
    l_rows["Score"]  = reg_detail["LScore"]
    l_rows["OppScore"] = reg_detail["WScore"]
    for c in STAT_COLS:
        l_rows[c] = reg_detail[f"L{c}"]
    l_rows["opp_FGM"]  = reg_detail["WFGM"];  l_rows["opp_FGA"]  = reg_detail["WFGA"]
    l_rows["opp_FGM3"] = reg_detail["WFGM3"]; l_rows["opp_FGA3"] = reg_detail["WFGA3"]
    l_rows["opp_OR"]   = reg_detail["WOR"];    l_rows["opp_DR"]   = reg_detail["WDR"]
    l_rows["opp_TO"]   = reg_detail["WTO"]

    both = pd.concat([w_rows, l_rows], ignore_index=True)

    agg_cols = {
        "Score": "mean", "OppScore": "mean",
        **{c: "mean" for c in STAT_COLS},
        "opp_FGM": "mean", "opp_FGA": "mean", "opp_FGM3": "mean",
        "opp_FGA3": "mean", "opp_OR": "mean", "opp_DR": "mean", "opp_TO": "mean",
    }
    agg = both.groupby(["Season","TeamID"]).agg(**{
        "GamesDetail": ("Score", "count"),
        "AvgScore": ("Score", "mean"), "AvgOppScore": ("OppScore", "mean"),
        **{c: (c, "mean") for c in STAT_COLS},
        "opp_FGM": ("opp_FGM","mean"), "opp_FGA": ("opp_FGA","mean"),
        "opp_FGM3": ("opp_FGM3","mean"), "opp_FGA3": ("opp_FGA3","mean"),
        "opp_OR": ("opp_OR","mean"), "opp_DR": ("opp_DR","mean"),
        "opp_TO": ("opp_TO","mean"),
    }).reset_index()

    # derived efficiency metrics
    agg["eFG"]       = (agg["FGM"] + 0.5 * agg["FGM3"]) / agg["FGA"].clip(lower=1)
    agg["opp_eFG"]   = (agg["opp_FGM"] + 0.5 * agg["opp_FGM3"]) / agg["opp_FGA"].clip(lower=1)
    agg["FT_Rate"]   = agg["FTM"] / agg["FTA"].clip(lower=1)
    agg["TO_Rate"]   = agg["TO"]
    agg["opp_TO_Rate"] = agg["opp_TO"]
    agg["OR_Rate"]   = agg["OR"] / (agg["OR"] + agg["opp_DR"]).clip(lower=1)
    agg["DR_Rate"]   = agg["DR"] / (agg["DR"] + agg["opp_OR"]).clip(lower=1)
    agg["ScoreDiff"] = agg["AvgScore"] - agg["AvgOppScore"]

    # ---- win%, momentum from compact results (vectorized) ----
    wc = reg_compact[["Season","WTeamID"]].copy().rename(columns={"WTeamID":"TeamID"})
    wc["Win"] = 1
    lc = reg_compact[["Season","LTeamID"]].copy().rename(columns={"LTeamID":"TeamID"})
    lc["Win"] = 0
    all_games = pd.concat([wc, lc], ignore_index=True)
    win_stats = all_games.groupby(["Season","TeamID"])["Win"].agg(
        WinPct="mean", TotalGames="count").reset_index()

    # momentum: last 14 days (DayNum > 118)
    wc_late = reg_compact.loc[reg_compact["DayNum"] > 118, ["Season","WTeamID"]].copy()
    wc_late = wc_late.rename(columns={"WTeamID":"TeamID"})
    wc_late["Win"] = 1
    lc_late = reg_compact.loc[reg_compact["DayNum"] > 118, ["Season","LTeamID"]].copy()
    lc_late = lc_late.rename(columns={"LTeamID":"TeamID"})
    lc_late["Win"] = 0
    late_games = pd.concat([wc_late, lc_late], ignore_index=True)
    momentum = late_games.groupby(["Season","TeamID"])["Win"].mean().reset_index()
    momentum.columns = ["Season","TeamID","Momentum"]

    # ---- quality of wins: fraction of wins vs top-25 opponents ----
    opp_wp = win_stats[["Season","TeamID","WinPct"]].copy()
    opp_wp.columns = ["Season","OppID","OppWinPct"]
    wins_df = reg_compact[["Season","WTeamID","LTeamID"]].copy()
    wins_df = wins_df.merge(opp_wp, left_on=["Season","LTeamID"],
                            right_on=["Season","OppID"], how="left")

    top25_cutoff = opp_wp.groupby("Season")["OppWinPct"].quantile(0.93).reset_index()
    top25_cutoff.columns = ["Season", "Top25Cutoff"]
    wins_df = wins_df.merge(top25_cutoff, on="Season", how="left")
    wins_df["IsQualityWin"] = (wins_df["OppWinPct"] >= wins_df["Top25Cutoff"]).astype(float)
    quality = wins_df.groupby(["Season","WTeamID"])["IsQualityWin"].mean().reset_index()
    quality.columns = ["Season","TeamID","QualityWinPct"]

    # ---- merge everything ----
    profile = agg.merge(win_stats, on=["Season","TeamID"], how="outer")
    profile = profile.merge(momentum, on=["Season","TeamID"], how="left")
    profile = profile.merge(quality, on=["Season","TeamID"], how="left")
    profile["Momentum"] = profile["Momentum"].fillna(profile["WinPct"])
    profile["QualityWinPct"] = profile["QualityWinPct"].fillna(0)

    return profile


print(f"{elapsed()} Building men's team profiles …")
m_profile = build_team_profiles(m_reg_detail, m_reg_compact)
print(f"{elapsed()}   → {len(m_profile)} rows, seasons {m_profile.Season.min()}-{m_profile.Season.max()}")

print(f"{elapsed()} Building women's team profiles …")
w_profile = build_team_profiles(w_reg_detail, w_reg_compact)
print(f"{elapsed()}   → {len(w_profile)} rows, seasons {w_profile.Season.min()}-{w_profile.Season.max()}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. MASSEY ORDINALS — PRE-TOURNEY RANKINGS (MEN ONLY)
# ─────────────────────────────────────────────────────────────────────────────

print(f"{elapsed()} Processing Massey ordinals …")
massey_pre = massey[massey["RankingDayNum"] == 133]
massey_avg = (massey_pre.groupby(["Season","TeamID"])["OrdinalRank"]
              .agg(MasseyAvg="mean", MasseyMedian="median", MasseyMin="min")
              .reset_index())
m_profile = m_profile.merge(massey_avg, on=["Season","TeamID"], how="left")

# ─────────────────────────────────────────────────────────────────────────────
# 5. ATTACH SEEDS
# ─────────────────────────────────────────────────────────────────────────────

m_profile = m_profile.merge(seeds, on=["Season","TeamID"], how="left")
w_profile = w_profile.merge(seeds, on=["Season","TeamID"], how="left")
m_profile["SeedNum"] = m_profile["SeedNum"].fillna(20)
w_profile["SeedNum"] = w_profile["SeedNum"].fillna(20)

n_m_2026 = int((m_profile["Season"] == PREDICTION_SEASON).sum())
n_w_2026 = int((w_profile["Season"] == PREDICTION_SEASON).sum())
assert n_m_2026 > 0 and n_w_2026 > 0, (
    f"Team profiles must include Season {PREDICTION_SEASON}; got men={n_m_2026}, women={n_w_2026}."
)
print(
    f"{elapsed()} Season {PREDICTION_SEASON} team profiles: men {n_m_2026} teams, "
    f"women {n_w_2026} teams (for inference)."
)

# ─────────────────────────────────────────────────────────────────────────────
# 6. DEFINE FEATURE SETS
# ─────────────────────────────────────────────────────────────────────────────

COMMON_FEATS = [
    "SeedNum", "WinPct", "Momentum", "eFG", "opp_eFG", "FT_Rate",
    "TO_Rate", "opp_TO_Rate", "OR_Rate", "DR_Rate", "ScoreDiff",
    "Ast", "Stl", "Blk", "AvgScore", "AvgOppScore", "QualityWinPct",
    "TotalGames",
]
MEN_EXTRA = ["MasseyAvg", "MasseyMedian", "MasseyMin"]
MEN_FEATS   = COMMON_FEATS + MEN_EXTRA
WOMEN_FEATS = COMMON_FEATS

# ─────────────────────────────────────────────────────────────────────────────
# 7. BUILD TRAINING SET — VECTORIZED
# ─────────────────────────────────────────────────────────────────────────────

def make_matchup_df(games_df, profiles, feature_cols, sample_frac=None, seed=42):
    """
    Fully vectorized: build diff-feature rows for game outcomes.
    Team1 = lower ID, Team2 = higher ID.  Target = 1 if lower-ID team won.
    """
    if sample_frac is not None:
        games_df = games_df.sample(frac=sample_frac, random_state=seed)

    df = games_df[["Season","WTeamID","LTeamID"]].copy()
    df["T1"] = np.minimum(df["WTeamID"], df["LTeamID"])
    df["T2"] = np.maximum(df["WTeamID"], df["LTeamID"])
    df["Target"] = (df["WTeamID"] == df["T1"]).astype(int)

    prof = profiles.set_index(["Season","TeamID"])[feature_cols]

    # merge T1 features
    t1_feats = df[["Season","T1"]].merge(
        prof, left_on=["Season","T1"], right_index=True, how="left"
    ).drop(columns=["Season","T1"])
    t1_feats.index = df.index

    # merge T2 features
    t2_feats = df[["Season","T2"]].merge(
        prof, left_on=["Season","T2"], right_index=True, how="left"
    ).drop(columns=["Season","T2"])
    t2_feats.index = df.index

    diff = t1_feats.values - t2_feats.values
    diff_cols = [f"{c}_diff" for c in feature_cols]
    diff_df = pd.DataFrame(diff, columns=diff_cols, index=df.index)

    result = pd.concat([df[["Season","T1","T2","Target"]], diff_df], axis=1)
    result = result.dropna(subset=diff_cols)
    return result


print(f"{elapsed()} Building training set …")

m_tourney_train = m_tourney[m_tourney["Season"] >= 2003]
w_tourney_train = w_tourney[w_tourney["Season"] >= 2010]
m_reg_train     = m_reg_compact[m_reg_compact["Season"] >= 2003]
w_reg_train     = w_reg_compact[w_reg_compact["Season"] >= 2010]

m_train_t = make_matchup_df(m_tourney_train, m_profile, MEN_FEATS)
m_train_t["IsTourney"] = 1
m_train_r = make_matchup_df(m_reg_train, m_profile, MEN_FEATS, sample_frac=0.15)
m_train_r["IsTourney"] = 0
m_train = pd.concat([m_train_t, m_train_r], ignore_index=True)

w_train_t = make_matchup_df(w_tourney_train, w_profile, WOMEN_FEATS)
w_train_t["IsTourney"] = 1
w_train_r = make_matchup_df(w_reg_train, w_profile, WOMEN_FEATS, sample_frac=0.15)
w_train_r["IsTourney"] = 0
w_train = pd.concat([w_train_t, w_train_r], ignore_index=True)

print(f"{elapsed()}   Men:   {len(m_train)} rows ({len(m_train_t)} tourney + {len(m_train_r)} reg)")
print(f"{elapsed()}   Women: {len(w_train)} rows ({len(w_train_t)} tourney + {len(w_train_r)} reg)")

# ─────────────────────────────────────────────────────────────────────────────
# 8. TRAIN LIGHTGBM MODELS ON GPU
# ─────────────────────────────────────────────────────────────────────────────

def train_lgb(train_df, feature_cols, label):
    diff_cols = [f"{c}_diff" for c in feature_cols]
    seasons = sorted(train_df["Season"].unique())
    val_seasons = seasons[-2:]

    trn = train_df[~train_df["Season"].isin(val_seasons)]
    val = train_df[train_df["Season"].isin(val_seasons)]

    w_trn = trn["IsTourney"].values * 4 + 1
    w_val = val["IsTourney"].values * 4 + 1

    dtrain = lgb.Dataset(trn[diff_cols], trn["Target"], weight=w_trn, feature_name=diff_cols)
    dval   = lgb.Dataset(val[diff_cols], val["Target"], weight=w_val, feature_name=diff_cols, reference=dtrain)

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 30,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 1.0,
        "verbosity": -1,
        "seed": 42,
        # CPU is sufficient for this data size; avoids GPU/OpenCL compile overhead.
        "n_jobs": -1,
    }

    model = lgb.train(
        params, dtrain,
        num_boost_round=3000,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(80), lgb.log_evaluation(200)],
    )
    best_iter = model.best_iteration
    best_ll = model.best_score["valid_0"]["binary_logloss"]
    print(f"  [{label}] val logloss={best_ll:.5f}, best_iter={best_iter}")

    # retrain on ALL data
    dall = lgb.Dataset(train_df[diff_cols], train_df["Target"],
                       weight=train_df["IsTourney"].values * 4 + 1,
                       feature_name=diff_cols)
    model_full = lgb.train(params, dall, num_boost_round=best_iter)

    imp = pd.Series(model_full.feature_importance("gain"), index=diff_cols)
    print(f"  [{label}] Top-5 features: {imp.nlargest(5).to_dict()}")

    return model_full, diff_cols


print(f"\n{elapsed()} Training men's model (GPU) …")
m_model, m_diff_cols = train_lgb(m_train, MEN_FEATS, "MEN")

print(f"\n{elapsed()} Training women's model (GPU) …")
w_model, w_diff_cols = train_lgb(w_train, WOMEN_FEATS, "WOMEN")

# ─────────────────────────────────────────────────────────────────────────────
# 9. GENERATE 2026 PREDICTIONS — VECTORIZED
# ─────────────────────────────────────────────────────────────────────────────

print(f"\n{elapsed()} Generating Season {PREDICTION_SEASON} predictions …")

sub = sample_sub.copy()
parts = sub["ID"].str.split("_", expand=True).astype(int)
sub["Season"] = parts[0]
sub["T1"] = parts[1]
sub["T2"] = parts[2]
sub["IsMen"] = sub["T1"].between(1000, 1999)

def predict_vectorized(sub_block, model, profile, feature_cols, diff_cols, season):
    """
    Uses one row per TeamID for `season` from `profile` (built from regular-season
    compact + detailed results). Rows missing after merge get NaN diffs → pred 0.5.
    """
    prof = profile[profile["Season"] == season].set_index("TeamID")[feature_cols]

    t1_feats = sub_block[["T1"]].merge(
        prof, left_on="T1", right_index=True, how="left"
    ).drop(columns=["T1"])
    t1_feats.index = sub_block.index

    t2_feats = sub_block[["T2"]].merge(
        prof, left_on="T2", right_index=True, how="left"
    ).drop(columns=["T2"])
    t2_feats.index = sub_block.index

    diff = t1_feats.values - t2_feats.values
    has_data = ~np.isnan(diff).any(axis=1)

    preds = np.full(len(sub_block), 0.5)
    if has_data.sum() > 0:
        preds[has_data] = model.predict(diff[has_data])
    return preds


men_mask = sub["IsMen"]
women_mask = ~sub["IsMen"]

sub.loc[men_mask, "Pred"] = predict_vectorized(
    sub.loc[men_mask], m_model, m_profile, MEN_FEATS, m_diff_cols, PREDICTION_SEASON)
sub.loc[women_mask, "Pred"] = predict_vectorized(
    sub.loc[women_mask], w_model, w_profile, WOMEN_FEATS, w_diff_cols, PREDICTION_SEASON)

sub["Pred"] = sub["Pred"].clip(CLIP_LO, CLIP_HI)

# ─────────────────────────────────────────────────────────────────────────────
# 10. WRITE & VALIDATE
# ─────────────────────────────────────────────────────────────────────────────

out = sub[["ID", "Pred"]].copy()
out_path = DATA.parent / "submission.csv"
out.to_csv(out_path, index=False)

assert len(out) == len(sample_sub), f"Row count mismatch: {len(out)} vs {len(sample_sub)}"
assert set(out["ID"]) == set(sample_sub["ID"]), "ID mismatch!"
assert out["Pred"].between(CLIP_LO, CLIP_HI).all(), "Preds out of clip range!"
assert not out["Pred"].isna().any(), "NaN found!"

n_men   = men_mask.sum()
n_women = women_mask.sum()
m_preds = sub.loc[men_mask, "Pred"]
w_preds = sub.loc[women_mask, "Pred"]

print(f"\n{'='*60}")
print(f"{elapsed()} Submission written: {out_path}")
print(f"  Total rows:  {len(out)}")
print(f"  Men's:       {n_men} matchups, pred mean={m_preds.mean():.4f}, std={m_preds.std():.4f}")
print(f"  Women's:     {n_women} matchups, pred mean={w_preds.mean():.4f}, std={w_preds.std():.4f}")
print(f"  Pred range:  [{out['Pred'].min():.4f}, {out['Pred'].max():.4f}]")
print(f"  At clip lo:  {(out['Pred']==CLIP_LO).sum()}")
print(f"  At clip hi:  {(out['Pred']==CLIP_HI).sum()}")
print(f"  Near 0.50:   {out['Pred'].between(0.45,0.55).sum()} / {len(out)}")
print(f"{'='*60}")
