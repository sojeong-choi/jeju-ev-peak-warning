# -*- coding: utf-8 -*-
"""
추가 분석 (논문 본문 외)

논문 본문 결과(표 2, 표 3, 그림 2·3)는 src/peak_warning.py 에서 재현합니다.
이 스크립트는 논문 작성 과정에서 결과를 점검하기 위해 돌린 보조 실험입니다.
  - 선형회귀·Ridge 회귀, 최근 4주 평균 등 추가 기준선과의 비교
  - LightGBM 기준 Diebold-Mariano 검정, 블록 부트스트랩 신뢰구간
  - 익일(24시간 전) 예측, 2022년 6월 수요 급감일 점검, 시간대별 오차
  - XGBClassifier 등 다른 경보 방식 비교
※ 여기서 LightGBM을 기준 모델로 쓴 부분은 비교 분석용이며, 논문의 제안 모델은 XGBoost입니다.

실행: python src/additional_analysis.py
입력: data/hourly_features.csv (data/README.md 참고)
결과: results/ 폴더 (결과_요약.txt, results.json, figures/)
"""
import json, os, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

# ============================== CONFIG ==============================
HOURLY_CSV = "data/hourly_features.csv"   # 시간별 자료 (13,104행: 2021-01-01 00시 ~ 2022-06-30 23시)
DT_COL = "datetime"                  # 시각 열
TARGET = "target"                    # 시간 비율배분 충전 수요(kWh) 열

WEATHER_COLS = ["temperature_mean_c", "temperature_min_c", "temperature_max_c",
                "rainfall_mean_mm", "rainfall_max_mm", "rain_yn",
                "snow_depth_max_cm", "snowfall_3h_max_cm", "snow_yn",
                "weather_station_count", "weather_missing_station_count"]
CAL_COLS = ["is_weekend", "is_holiday", "day_before_holiday", "day_after_holiday"]

# 세션 원자료 (6월 점검·전처리 건수·급속/완속 비중용). 없으면 None
SESSIONS_CSV = None                  # 예: "jeju_charging_sessions.csv"
S_START, S_END = "충전시작일시", "충전종료일시"
S_ENERGY, S_DURATION = "충전량", "충전시간"     # 충전시간 단위: 분
S_TYPE = "충전기구분"                # 급속/완속 구분 열 (없으면 None)
S_ENCODING = "cp949"

OUT = "results"
SEED = 42
PAPER_THR = 2946.09                  # 논문의 운영 경보 기준 (검증용)
# ====================================================================

os.makedirs(f"{OUT}/figures", exist_ok=True)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             precision_score, recall_score, f1_score,
                             matthews_corrcoef, balanced_accuracy_score,
                             average_precision_score, confusion_matrix)
import lightgbm as lgb
import xgboost as xgb

R = {}  # 모든 결과

# ---------------------------------------------------------------- 데이터
df = pd.read_csv(HOURLY_CSV, parse_dates=[DT_COL]).sort_values(DT_COL).set_index(DT_COL)
full_idx = pd.date_range(df.index.min(), df.index.max(), freq="h")
df = df.reindex(full_idx)
df[TARGET] = df[TARGET].fillna(0.0)
y_all = df[TARGET]
W = [c for c in WEATHER_COLS if c in df.columns]
missing_w = [c for c in WEATHER_COLS if c not in df.columns]
if missing_w: print("[알림] 없는 기상 열(제외):", missing_w)
if "is_weekend" not in df.columns:
    df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)
for c in CAL_COLS:
    if c not in df.columns:
        print(f"[알림] {c} 열이 없어 0으로 둡니다. 공휴일 열 이름을 CONFIG에서 확인하세요.")
        df[c] = 0
df[W] = df[W].ffill().bfill()

def time_feats(idx):
    h, d, m = idx.hour, idx.dayofweek, idx.month
    return pd.DataFrame({"hour_sin": np.sin(2*np.pi*h/24), "hour_cos": np.cos(2*np.pi*h/24),
                         "dow_sin": np.sin(2*np.pi*d/7), "dow_cos": np.cos(2*np.pi*d/7),
                         "month_sin": np.sin(2*np.pi*(m-1)/12), "month_cos": np.cos(2*np.pi*(m-1)/12)},
                        index=idx)

def build(horizon):
    """horizon=1: 1시간 전 예측(직전 1시간 수요·동시각 기상), horizon=24: 익일 예측"""
    X = time_feats(df.index).join(df[CAL_COLS])
    if horizon == 1:
        X = X.join(df[W])
        X["target_lag_1h"] = y_all.shift(1)
        X["target_lag_24h"] = y_all.shift(24)
        X["target_lag_168h"] = y_all.shift(168)
        X["target_roll24_mean_prev"] = y_all.shift(1).rolling(24).mean()
    else:
        X = X.join(df[W].shift(24).add_suffix("_prevday"))
        X["target_lag_24h"] = y_all.shift(24)
        X["target_lag_168h"] = y_all.shift(168)
        X["target_roll24_mean_prev24"] = y_all.shift(24).rolling(24).mean()
    return X

X1, X24 = build(1), build(24)
valid = X1.notna().all(axis=1) & X24.notna().all(axis=1)
idx = df.index[valid]
R["n_valid_hours"] = int(valid.sum())

def sl(a, b): return (idx >= pd.Timestamp(a)) & (idx < pd.Timestamp(b))
TR = sl("2021-01-01", "2022-01-01"); VA = sl("2022-01-01", "2022-04-01")
TE = sl("2022-04-01", "2022-07-01"); FIN = sl("2021-01-01", "2022-04-01")
y = y_all.loc[idx]

thr = float(y_all["2021"].quantile(0.9))
R["threshold_2021_q90"] = thr
if abs(thr - PAPER_THR) > 1: print(f"[주의] 2021년 90분위({thr:.2f})가 논문 기준({PAPER_THR})과 다릅니다.")
thr_sens = float(y_all[:"2022-03-31"].quantile(0.9))
R["threshold_sensitivity_q90"] = thr_sens

# ---------------------------------------------------------------- 모델
LGB_P = dict(n_estimators=700, learning_rate=0.03, num_leaves=31, max_depth=-1, min_child_samples=25,
             subsample=0.85, subsample_freq=1, colsample_bytree=0.85, reg_alpha=0.1, reg_lambda=1.0,
             random_state=SEED, n_jobs=4, verbose=-1)
XGB_P = dict(n_estimators=700, learning_rate=0.03, max_depth=5, min_child_weight=5, subsample=0.85,
             colsample_bytree=0.85, reg_alpha=0.1, reg_lambda=2.0, random_state=SEED, n_jobs=4,
             objective="reg:squarederror")

def fit_pred(name, X, trm, tem, w=None, alpha=1.0):
    Xtr, ytr, Xte = X.loc[idx[trm]], y[trm], X.loc[idx[tem]]
    if name == "lin": m = LinearRegression()
    elif name == "ridge": m = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    elif name == "lgb": m = lgb.LGBMRegressor(**LGB_P)
    elif name == "xgb": m = xgb.XGBRegressor(**XGB_P)
    if name == "xgb" and w is not None:
        m.fit(Xtr, ytr, sample_weight=np.where(ytr >= thr, w, 1.0))
    else:
        m.fit(Xtr, ytr)
    return m, np.asarray(m.predict(Xte))

def reg_metrics(yt, yp):
    yt, yp = np.asarray(yt), np.asarray(yp); nz = yt != 0
    return {"MAE": mean_absolute_error(yt, yp), "RMSE": mean_squared_error(yt, yp) ** 0.5,
            "R2": r2_score(yt, yp), "MAPE_nonzero": float(np.mean(np.abs((yt[nz]-yp[nz])/yt[nz]))*100),
            "WAPE": float(np.sum(np.abs(yt-yp))/np.sum(np.abs(yt))*100)}

def peak_metrics(yt, score, t, pred=None):
    lab = (np.asarray(yt) >= thr).astype(int)
    pr = (np.asarray(score) >= t).astype(int) if pred is None else pred
    tn, fp, fn, tp = confusion_matrix(lab, pr, labels=[0, 1]).ravel()
    return {"precision": precision_score(lab, pr, zero_division=0)*100,
            "recall": recall_score(lab, pr, zero_division=0)*100,
            "F1": f1_score(lab, pr, zero_division=0)*100, "MCC": matthews_corrcoef(lab, pr),
            "balanced_acc": balanced_accuracy_score(lab, pr)*100,
            "PR_AUC": average_precision_score(lab, score), "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}

yte = y[TE].values
# 재학습 여부 확인: 2021만 학습 vs 2021.01~2022.03 학습
_, p_lgb_2021 = fit_pred("lgb", X1, TR, TE)
m_lgb, p_lgb = fit_pred("lgb", X1, FIN, TE)
R["retrain_check"] = {"LightGBM_train2021_only": reg_metrics(yte, p_lgb_2021),
                      "LightGBM_train2021_2022Q1": reg_metrics(yte, p_lgb),
                      "paper_reported_MAE": 178.28}

# Ridge alpha: 검증 구간에서 선택
best = min([0.1, 1, 10, 100, 1000], key=lambda a: mean_absolute_error(y[VA], fit_pred("ridge", X1, TR, VA, alpha=a)[1]))
R["ridge_alpha"] = best

preds = {"선형회귀": fit_pred("lin", X1, FIN, TE)[1], "Ridge 회귀": fit_pred("ridge", X1, FIN, TE, alpha=best)[1],
         "LightGBM": p_lgb, "XGBoost": fit_pred("xgb", X1, FIN, TE)[1]}
# 가중치 선택 (2021 학습, 2022Q1 검증 F1)
wsel = {}
for w in [1, 2, 3, 5]:
    _, pv = fit_pred("xgb", X1, TR, VA, w=w)
    wsel[w] = peak_metrics(y[VA], pv, thr)["F1"]
R["weight_selection_val_F1"] = wsel
R["weight_selected"] = int(max(wsel, key=wsel.get))
for w in [1, 2, 3, 5]:
    preds[f"XGBoost (가중치 {w})"] = fit_pred("xgb", X1, FIN, TE, w=w)[1]

# 단순 기준선
lag = lambda k: y_all.shift(k).loc[idx[TE]].values
preds["24시간 지연 기준선"] = lag(24)
preds["168시간 지연 기준선"] = lag(168)
preds["최근 4주 동일 요일·시각 평균"] = np.nanmean(np.vstack([lag(168*k) for k in range(1, 5)]), axis=0)

R["regression_test"] = {k: reg_metrics(yte, v) for k, v in preds.items()}

# 익일 예측
_, p_da = fit_pred("lgb", X24, FIN, TE)
R["horizon"] = {"1h": {**reg_metrics(yte, p_lgb), "peak_F1": peak_metrics(yte, p_lgb, thr)["F1"]},
                "day_ahead": {**reg_metrics(yte, p_da), "peak_F1": peak_metrics(yte, p_da, thr)["F1"]}}

# 피크 경보 비교 (같은 기준 thr)
how = pd.DataFrame({"y": y[FIN].values, "dow": idx[FIN].dayofweek, "h": idx[FIN].hour}).groupby(["dow", "h"])["y"].mean()
rule_score = np.array([how[(d_, h_)] for d_, h_ in zip(idx[TE].dayofweek, idx[TE].hour)])
peak = {"요일×시각 평균 규칙": peak_metrics(yte, rule_score, thr),
        "24시간 지연값": peak_metrics(yte, lag(24), thr),
        "LightGBM (비가중)": peak_metrics(yte, p_lgb, thr)}
for w in [1, 2, 3, 5]:
    peak[f"XGBoost (가중치 {w})"] = peak_metrics(yte, preds[f"XGBoost (가중치 {w})"], thr)
clf = xgb.XGBClassifier(**{k: v for k, v in XGB_P.items() if k != "objective"}, objective="binary:logistic")
clf.fit(X1.loc[idx[FIN]], (y[FIN] >= thr).astype(int))
proba = clf.predict_proba(X1.loc[idx[TE]])[:, 1]
peak["XGBClassifier"] = peak_metrics(yte, proba, 0.5)
R["peak_test_same_threshold"] = peak
R["peak_share_test"] = float(np.mean(yte >= thr) * 100)
# LightGBM 경보 기준 민감도
R["lgb_sensitivity"] = {}
for q in [0.8, 0.9, 0.95]:
    t = float(y_all[:"2022-03-31"].quantile(q))
    lab = (yte >= t).astype(int); pr = (p_lgb >= t).astype(int)
    R["lgb_sensitivity"][q] = {"thr": t, "F1": f1_score(lab, pr)*100, "recall": recall_score(lab, pr)*100,
                               "precision": precision_score(lab, pr, zero_division=0)*100}

# Diebold-Mariano (Newey-West, 24시차) + 블록 부트스트랩
def dm_test(e1, e2, power=2, L=24):
    d_ = np.abs(e1)**power - np.abs(e2)**power; n = len(d_); dm = d_ - d_.mean()
    v = np.sum(dm*dm)/n
    for k in range(1, L+1):
        v += 2*(1-k/(L+1))*np.sum(dm[k:]*dm[:-k])/n
    stat = d_.mean()/np.sqrt(v/n)
    from math import erf, sqrt
    p = 2*(1-0.5*(1+erf(abs(stat)/sqrt(2))))
    return float(stat), float(p)
e_lgb, e_lin = yte - p_lgb, yte - preds["선형회귀"]
rng = np.random.default_rng(SEED); n = len(yte); B = 24; diffs = []
for _ in range(2000):
    starts = rng.integers(0, n-B, size=n//B+1)
    ii = np.concatenate([np.arange(s, s+B) for s in starts])[:n]
    diffs.append(np.mean(np.abs(e_lin[ii])) - np.mean(np.abs(e_lgb[ii])))
R["significance_LGB_vs_linear"] = {"DM_squared": dm_test(e_lgb, e_lin, 2), "DM_absolute": dm_test(e_lgb, e_lin, 1),
                                   "MAE_diff_lin_minus_lgb_95CI": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}

# 6월 말 점검
daily = y_all["2022-03-01":"2022-06-30"].resample("D").sum()
ref = daily.shift(1).rolling(28, min_periods=14).median()
flag = daily[(daily < 0.6*ref) & (daily.index >= "2022-06-01")]
R["june_check"] = {"flagged_days": [str(x.date()) for x in flag.index],
                   "daily_kWh_june": {str(k.date()): float(v) for k, v in daily["2022-06"].items()}}
if len(flag):
    cut = flag.index.min()
    keep = idx[TE] < cut
    R["june_check"]["first_flagged_day"] = str(cut.date())
    R["june_check"]["LightGBM_excluding_flagged"] = reg_metrics(yte[keep], p_lgb[keep])
if SESSIONS_CSV:
    s = pd.read_csv(SESSIONS_CSV, encoding=S_ENCODING)
    st = pd.to_datetime(s[S_START], errors="coerce"); en = pd.to_datetime(s[S_END], errors="coerce")
    R["june_check"]["sessions_per_day_june"] = st[(st >= "2022-06-01") & (st < "2022-07-01")].dt.date.value_counts().sort_index().astype(int).to_dict()
    R["june_check"]["sessions_per_day_june"] = {str(k): v for k, v in R["june_check"]["sessions_per_day_june"].items()}
    dur = pd.to_numeric(s[S_DURATION], errors="coerce"); en_ = pd.to_numeric(s[S_ENERGY], errors="coerce")
    R["preprocessing_counts"] = {"total": int(len(s)), "start_or_end_missing": int((st.isna() | en.isna()).sum()),
                                 "duration_negative": int((dur < 0).sum()), "duration_zero": int((dur == 0).sum()),
                                 "duration_over_24h": int((dur > 24*60).sum()), "energy_missing_or_negative": int((en_.isna() | (en_ < 0)).sum()),
                                 "exact_duplicates": int(s.duplicated().sum()), "end_before_start": int((en < st).sum())}
    if S_TYPE and S_TYPE in s.columns:
        g = s.groupby(S_TYPE)
        R["charger_type_share"] = {"sessions_%": (g.size()/len(s)*100).round(2).to_dict(),
                                   "energy_%": (g[S_ENERGY].sum()/s[S_ENERGY].sum()*100).round(2).to_dict()}

# 시간대별 오차
hh = idx[TE].hour; err = p_lgb - yte
R["hourly_error"] = {int(h): {"MAE": float(np.mean(np.abs(err[hh == h]))), "bias": float(np.mean(err[hh == h]))} for h in range(24)}
pk = (hh >= 11) & (hh <= 18)
R["peak_hours_11_18"] = {"MAE": float(np.mean(np.abs(err[pk]))), "bias": float(np.mean(err[pk]))}
R["other_hours"] = {"MAE": float(np.mean(np.abs(err[~pk]))), "bias": float(np.mean(err[~pk]))}

# SHAP 변수군 합계
try:
    import shap
    sv = shap.TreeExplainer(m_lgb).shap_values(X1.loc[idx[TE]])
    imp = pd.Series(np.abs(sv).mean(0), index=X1.columns)
    grp = lambda c: ("시차" if c.startswith("target_") else "시간주기" if c.endswith(("_sin", "_cos"))
                     else "달력" if c in CAL_COLS else "기상")
    R["shap_group_sum"] = imp.groupby(imp.index.map(grp)).sum().round(2).to_dict()
    R["shap_top10"] = imp.sort_values(ascending=False).head(10).round(2).to_dict()
except Exception as ex:
    R["shap_group_sum"] = f"shap 미설치 또는 오류: {ex}"

# ---------------------------------------------------------------- 저장
def conv(o):
    if isinstance(o, dict): return {str(k): conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [conv(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    return o
json.dump(conv(R), open(f"{OUT}/results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

f2 = lambda v: f"{v:.2f}"
L = []
L.append("=== 실험 결과 요약 ===\n")
rc = R["retrain_check"]
L.append(f"[확인] LightGBM 학습 기간별: 2021만 학습 MAE {rc['LightGBM_train2021_only']['MAE']:.2f} / "
         f"2021.01~2022.03 학습 MAE {rc['LightGBM_train2021_2022Q1']['MAE']:.2f} (학습 기간에 따른 LightGBM 성능 차이 확인)")
L.append(f"[확인] 2021년 90분위 = {thr:.2f} kWh, 2021.01~2022.03 90분위 = {thr_sens:.2f} kWh\n")
L.append("■ 전처리·충전기 유형: " + json.dumps(R.get("preprocessing_counts", "SESSIONS_CSV 지정 필요"), ensure_ascii=False))
L.append("  " + json.dumps(R.get("charger_type_share", "S_TYPE 지정 필요"), ensure_ascii=False))
L.append(f"■ 가중치별 검증 F1: {', '.join(f'w={k}: {v:.2f}%' for k, v in wsel.items())} → 선택 {R['weight_selected']}")
L.append(f"■ Ridge alpha (검증 선택): {best}")
L.append("■ 표 (MAE / RMSE / MAPE / R² / WAPE):")
for k in ["Ridge 회귀", "168시간 지연 기준선", "최근 4주 동일 요일·시각 평균", "선형회귀", "LightGBM", "XGBoost (가중치 3)", "24시간 지연 기준선"]:
    m = R["regression_test"][k]
    L.append(f"   {k}: {m['MAE']:.2f} / {m['RMSE']:.2f} / {m['MAPE_nonzero']:.2f} / {m['R2']:.4f} / {m['WAPE']:.2f}")
s_ = R["significance_LGB_vs_linear"]
L.append(f"■ DM 검정(제곱오차): 통계량 {s_['DM_squared'][0]:.3f}, p={s_['DM_squared'][1]:.4f}; "
         f"(절대오차): {s_['DM_absolute'][0]:.3f}, p={s_['DM_absolute'][1]:.4f}; MAE 차이 95% CI {s_['MAE_diff_lin_minus_lgb_95CI'][0]:.2f}~{s_['MAE_diff_lin_minus_lgb_95CI'][1]:.2f} kWh")
jc = R["june_check"]
L.append(f"■ 6월 점검: 급감 의심일 {jc['flagged_days']}")
if "LightGBM_excluding_flagged" in jc:
    m = jc["LightGBM_excluding_flagged"]
    L.append(f"   {jc['first_flagged_day']} 이후 제외 시 RMSE {m['RMSE']:.2f}, WAPE {m['WAPE']:.2f}%, MAPE {m['MAPE_nonzero']:.2f}%")
if "sessions_per_day_june" in jc: L.append(f"   6월 일별 세션 수: {jc['sessions_per_day_june']}")
h_ = R["horizon"]["day_ahead"]
L.append(f"■ 익일 예측: MAE {h_['MAE']:.2f}, WAPE {h_['WAPE']:.2f}%, R² {h_['R2']:.4f}, 경보 F1 {h_['peak_F1']:.2f}%")
L.append(f"   (참고: 1시간 전 예측 LightGBM MAE {R['horizon']['1h']['MAE']:.2f}, 경보 F1 {R['horizon']['1h']['peak_F1']:.2f}%)")
L.append(f"■ 표 (정밀도 / 재현율 / F1 / MCC / PR-AUC), 테스트 실제 피크 비율 {R['peak_share_test']:.1f}%:")
for k, m in peak.items():
    L.append(f"   {k}: {m['precision']:.2f} / {m['recall']:.2f} / {m['F1']:.2f} / {m['MCC']:.3f} / {m['PR_AUC']:.3f}  (TP {m['TP']}, FP {m['FP']}, FN {m['FN']})")
L.append(f"■ SHAP 변수군 합계: {R['shap_group_sum']}")
L.append(f"■ 11~18시 MAE {R['peak_hours_11_18']['MAE']:.2f}, 편향 {R['peak_hours_11_18']['bias']:.2f} / "
         f"그 외 MAE {R['other_hours']['MAE']:.2f}, 편향 {R['other_hours']['bias']:.2f} (kWh, 편향=예측-실제)")
open(f"{OUT}/결과_요약.txt", "w", encoding="utf-8").write("\n".join(L))
print("\n".join(L))

# ---------------------------------------------------------------- 그림
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for cand in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]:
    if any(cand == f.name for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = cand; break
plt.rcParams.update({"axes.unicode_minus": False, "font.size": 11})
def sv_(fig, name): fig.tight_layout(); fig.savefig(f"{OUT}/figures/{name}", dpi=200); plt.close(fig)
def clean(ax):
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.grid(axis="y", lw=0.4, alpha=0.5)

# 그림: 시간대별 평균
hm = y_all.groupby(y_all.index.hour).mean()
fig, ax = plt.subplots(figsize=(10, 3.5)); ax.plot(hm.index, hm.values, "o-", color="#1f4e79")
ax.axhline(thr, ls="--", color="#c55a11", lw=1, label=f"운영 경보 기준 {thr:,.0f} kWh")
ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("시각"); ax.set_ylabel("평균 충전 수요 (kWh)")
ax.legend(frameon=False, loc="upper left"); clean(ax); sv_(fig, "fig2_hourly_mean.png")
# 그림: 주간 평균 + 분할
wk = y_all.resample("W").mean()
fig, ax = plt.subplots(figsize=(10, 3.5)); ax.plot(wk.index, wk.values, color="#1f4e79")
for a, b, c, t in [("2021-01-01", "2022-01-01", "#e2efda", "학습"), ("2022-01-01", "2022-04-01", "#fff2cc", "검증"), ("2022-04-01", "2022-07-01", "#fce4d6", "테스트")]:
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=c, alpha=0.6, lw=0)
    ax.text(pd.Timestamp(a) + (pd.Timestamp(b)-pd.Timestamp(a))/2, ax.get_ylim()[0], t, ha="center", va="bottom", fontsize=10)
ax.set_ylabel("주간 평균 시간별 수요 (kWh)"); clean(ax); sv_(fig, "fig4_weekly_split.png")
# 그림: 실제 vs 예측
te_idx = idx[TE]
fig, axs = plt.subplots(2, 1, figsize=(10, 6.5))
k = 24*7
axs[0].plot(te_idx[:k], yte[:k], color="#333", lw=1.2, label="실제"); axs[0].plot(te_idx[:k], p_lgb[:k], color="#1f77b4", lw=1.2, label="LightGBM 예측")
axs[0].axhline(thr, ls="--", color="#c55a11", lw=1, label=f"운영 경보 기준 {thr:,.0f} kWh")
axs[0].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18)); axs[0].set_ylabel("kWh")
dd = pd.DataFrame({"y": yte, "p": p_lgb}, index=te_idx).resample("D").mean()
axs[1].plot(dd.index, dd["y"], color="#333", label="실제(일평균)"); axs[1].plot(dd.index, dd["p"], color="#1f77b4", label="예측(일평균)")
axs[1].set_ylabel("kWh"); axs[1].legend(frameon=False, loc="lower left")
for a in axs: clean(a)
sv_(fig, "fig5_actual_vs_pred.png")
# 그림: 시간대별 MAE·편향
he = pd.DataFrame(R["hourly_error"]).T
fig, ax = plt.subplots(figsize=(10, 3.8)); ax.plot(he.index.astype(int), he["MAE"], "o-", color="#1f4e79", label="평균 절대오차")
ax.plot(he.index.astype(int), he["bias"], "s--", color="#c55a11", label="평균 편향(예측-실제)"); ax.axhline(0, color="#999", lw=0.8)
ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("시각"); ax.set_ylabel("kWh"); ax.legend(frameon=False, ncol=2, loc="upper left")
clean(ax); sv_(fig, "fig9_hourly_error.png")
# 그림: 요일×시각 히트맵(컬러바 포함)과 평일·주말 곡선
hmap = y_all.groupby([y_all.index.dayofweek, y_all.index.hour]).mean().unstack()
fig, axs = plt.subplots(1, 2, figsize=(10, 4.1), gridspec_kw={"width_ratios": [1.5, 1]})
im = axs[0].imshow(hmap.values, aspect="auto", cmap="Blues"); axs[0].set_yticks(range(7)); axs[0].set_yticklabels(list("월화수목금토일"))
axs[0].set_xticks(range(0, 24, 3)); axs[0].set_xlabel("시각"); fig.colorbar(im, ax=axs[0], label="kWh (진할수록 큼)")
wd = y_all[y_all.index.dayofweek < 5].groupby(lambda t: t.hour).mean(); we = y_all[y_all.index.dayofweek >= 5].groupby(lambda t: t.hour).mean()
axs[1].plot(wd.index, wd.values, "-", color="#1f4e79", label="평일"); axs[1].plot(we.index, we.values, "--", color="#c55a11", label="주말")
axs[1].set_xlabel("시각"); axs[1].set_ylabel("kWh"); axs[1].legend(frameon=False); clean(axs[1]); sv_(fig, "fig10_dow_hour.png")
print(f"\n완료: {OUT}/결과_요약.txt, {OUT}/results.json, {OUT}/figures/")
