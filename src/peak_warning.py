# -*- coding: utf-8 -*-
"""
제주지역 시간대별 전기차 충전 수요 예측을 통한 피크 경보 모델 (논문 본문 실험)

1) 시간별 충전 수요 예측: XGBoost 회귀(제안) vs LightGBM 회귀 vs 24·168시간 지연 기준선  -> 논문 표 2
2) 피크 경보: 피크 시간에 가중치(w=1,2,3,5)를 준 XGBoost로 예측값이 기준 이상이면 경보  -> 논문 표 3, 그림 2
3) 주요 변수: 수요 예측 XGBoost의 SHAP 중요도                                              -> 논문 그림 3

실행: python src/peak_warning.py
입력: data/hourly_features.csv (형식은 data/README.md)
결과: results/peak_warning/
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, recall_score, f1_score, confusion_matrix)

warnings.filterwarnings("ignore")

# ============================== CONFIG ==============================
HOURLY_CSV = "data/hourly_features.csv"
DT_COL, TARGET = "datetime", "target"
WEATHER_COLS = ["temperature_mean_c", "temperature_min_c", "temperature_max_c",
                "rainfall_mean_mm", "rainfall_max_mm", "rain_yn",
                "snow_depth_max_cm", "snowfall_3h_max_cm", "snow_yn"]
CAL_COLS = ["is_weekend", "is_holiday", "day_before_holiday", "day_after_holiday"]

# 학습 2021년, 검증 2022년 1분기, 테스트 2022년 2분기. 최종 모델은 검증 구간까지 포함해 학습
TRAIN_START, TEST_START, TEST_END = "2021-01-01", "2022-04-01", "2022-07-01"
THRESHOLD_YEAR = "2021"      # 피크 기준: 이 기간 시간별 수요의 90백분위수 (논문 2,946.09 kWh)
PEAK_WEIGHTS = [1, 2, 3, 5]  # 피크 시간 가중치 후보
FINAL_WEIGHT = 3             # 재현율과 오경보의 절충으로 선택한 값
SEED = 42
OUT = "results/peak_warning"
# ====================================================================

# 논문 4.1절: 두 부스팅 모델의 공통 설정과 트리 복잡도
COMMON = dict(n_estimators=700, learning_rate=0.03, subsample=0.85,
              colsample_bytree=0.85, random_state=SEED, n_jobs=4)
XGB_PARAMS = dict(COMMON, max_depth=5, objective="reg:squarederror")
LGB_PARAMS = dict(COMMON, num_leaves=31, subsample_freq=1, verbose=-1)


def load_hourly(path):
    df = pd.read_csv(path, parse_dates=[DT_COL]).sort_values(DT_COL).set_index(DT_COL)
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h"))
    df[TARGET] = df[TARGET].fillna(0.0)          # 충전 기록이 없는 시간은 0
    if "is_weekend" not in df.columns:
        df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)
    for c in CAL_COLS:
        if c not in df.columns:
            df[c] = 0
    weather = [c for c in WEATHER_COLS if c in df.columns]
    df[weather] = df[weather].ffill().bfill()
    return df, weather


def build_features(df, weather):
    """시간·요일·월 주기(sin·cos) + 달력 + 기상 + 1·24·168시간 전 수요 + 직전 24시간 평균"""
    idx, y = df.index, df[TARGET]
    X = pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * idx.hour / 24), "hour_cos": np.cos(2 * np.pi * idx.hour / 24),
        "dow_sin": np.sin(2 * np.pi * idx.dayofweek / 7), "dow_cos": np.cos(2 * np.pi * idx.dayofweek / 7),
        "month_sin": np.sin(2 * np.pi * (idx.month - 1) / 12), "month_cos": np.cos(2 * np.pi * (idx.month - 1) / 12),
    }, index=idx)
    X = X.join(df[CAL_COLS]).join(df[weather])
    X["lag_1h"] = y.shift(1)
    X["lag_24h"] = y.shift(24)
    X["lag_168h"] = y.shift(168)
    X["prev24_mean"] = y.shift(1).rolling(24).mean()
    return X.dropna()


def regression_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
            "R2": r2_score(y_true, y_pred),
            "WAPE": np.abs(y_true - y_pred).sum() / np.abs(y_true).sum() * 100}


def peak_metrics(y_true, y_pred, thr):
    actual = (np.asarray(y_true) >= thr).astype(int)
    warned = (np.asarray(y_pred) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(actual, warned, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(actual, warned) * 100,
            "recall": recall_score(actual, warned, zero_division=0) * 100,
            "F1": f1_score(actual, warned, zero_division=0) * 100,
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def main():
    os.makedirs(OUT, exist_ok=True)
    df, weather = load_hourly(HOURLY_CSV)
    X = build_features(df, weather)
    y = df.loc[X.index, TARGET]
    print(f"사용 시간 수: {len(X):,}")

    train = (X.index >= TRAIN_START) & (X.index < TEST_START)
    test = (X.index >= TEST_START) & (X.index < TEST_END)
    X_tr, y_tr, X_te, y_te = X[train], y[train], X[test], y[test]

    thr = float(df.loc[THRESHOLD_YEAR, TARGET].quantile(0.9))
    print(f"피크 기준 ({THRESHOLD_YEAR}년 90백분위수): {thr:,.2f} kWh, "
          f"테스트 실제 피크 {int((y_te >= thr).sum())}시간 ({(y_te >= thr).mean() * 100:.1f}%)")

    # ---------- 1) 수요 예측 (표 2)
    xgb_model = xgb.XGBRegressor(**XGB_PARAMS).fit(X_tr, y_tr)
    lgb_model = lgb.LGBMRegressor(**LGB_PARAMS).fit(X_tr, y_tr)
    demand = {
        "XGBoost 회귀 (제안)": xgb_model.predict(X_te),
        "LightGBM 회귀": lgb_model.predict(X_te),
        "24시간 지연 기준선": X_te["lag_24h"].values,
        "168시간 지연 기준선": X_te["lag_168h"].values,
    }
    table2 = {name: regression_metrics(y_te, pred) for name, pred in demand.items()}

    # ---------- 2) 피크 경보 (표 3, 그림 2): 피크 시간 오차에 가중치 w
    weights_result = {}
    for w in PEAK_WEIGHTS:
        sample_weight = np.where(y_tr >= thr, w, 1.0)
        model = xgb.XGBRegressor(**XGB_PARAMS).fit(X_tr, y_tr, sample_weight=sample_weight)
        weights_result[w] = peak_metrics(y_te, model.predict(X_te), thr)

    # ---------- 3) 주요 변수 (그림 3)
    try:
        import shap
        sv = shap.TreeExplainer(xgb_model).shap_values(X_te)
        shap_rank = pd.Series(np.abs(sv).mean(axis=0), index=X_te.columns).sort_values(ascending=False)
        shap_top = shap_rank.head(10).round(2).to_dict()
    except ImportError:
        shap_top = "shap 패키지가 없어 건너뜀 (pip install shap)"

    # ---------- 출력
    lines = ["[표 2] 수요 예측 성능 (테스트)", f"{'모델':<16}{'MAE':>9}{'RMSE':>9}{'R2':>8}{'WAPE%':>8}"]
    for name, m in table2.items():
        lines.append(f"{name:<16}{m['MAE']:>9.2f}{m['RMSE']:>9.2f}{m['R2']:>8.4f}{m['WAPE']:>8.2f}")
    lines += ["", f"[표 3] 피크 경보 성능 (기준 {thr:,.2f} kWh)",
              f"{'가중치':<8}{'정확도%':>9}{'재현율%':>9}{'F1%':>8}{'놓친 피크':>9}{'오경보':>7}"]
    for w, m in weights_result.items():
        mark = "  <- 제안" if w == FINAL_WEIGHT else ("  (비가중)" if w == 1 else "")
        lines.append(f"w={w:<6}{m['accuracy']:>9.2f}{m['recall']:>9.2f}{m['F1']:>8.2f}{m['FN']:>9}{m['FP']:>7}{mark}")
    lines += ["", "[그림 3] XGBoost SHAP 상위 변수", str(shap_top)]
    report = "\n".join(lines)
    print("\n" + report)

    with open(f"{OUT}/summary.txt", "w", encoding="utf-8") as f:
        f.write(report)
    with open(f"{OUT}/results.json", "w", encoding="utf-8") as f:
        json.dump({"threshold_kWh": thr, "table2": table2,
                   "peak_warning_by_weight": {str(k): v for k, v in weights_result.items()},
                   "final_weight": FINAL_WEIGHT, "shap_top10": shap_top},
                  f, ensure_ascii=False, indent=2, default=float)
    print(f"\n저장: {OUT}/summary.txt, {OUT}/results.json")


if __name__ == "__main__":
    main()
