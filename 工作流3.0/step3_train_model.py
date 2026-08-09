"""Step3: 训练销量预测模型（LightGBM + 随机森林对比）"""

import json
from datetime import datetime

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from config import DATA_DIR, DOCS_DIR, MODEL_MODE

FEATURE_CSV = DATA_DIR / "配料_onehot_特征表.csv"
MODEL_PATH = DATA_DIR / "奶茶销量预测模型_lgb.pkl"
FEATURE_NAMES_PATH = DATA_DIR / "feature_names.txt"
MODEL_META_PATH = DATA_DIR / "model_meta.json"
COMPARISON_REPORT = DOCS_DIR / "模型对比报告.md"

LGB_PARAMS = dict(
    n_estimators=500,
    max_depth=7,
    learning_rate=0.03,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1,
    random_state=42,
    verbose=-1,
)

RF_PARAMS = dict(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1,
)


def evaluate(true: np.ndarray, pred: np.ndarray) -> dict:
    mape = np.mean(np.abs((true - pred) / np.maximum(true, 1))) * 100
    return {
        "r2": r2_score(true, pred),
        "mae": mean_absolute_error(true, pred),
        "rmse": mean_squared_error(true, pred) ** 0.5,
        "mape": mape,
    }


def print_metrics(label: str, metrics: dict):
    print(f"{label}: R2={metrics['r2']:.4f}, MAE={metrics['mae']:.1f}, "
          f"RMSE={metrics['rmse']:.1f}, MAPE={metrics['mape']:.1f}%")


def cross_validate(model_cls, params, X_train, y_train_log):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_metrics = []
    for fold, (tr_idx, val_idx) in enumerate(kf.split(X_train)):
        model = model_cls(**params)
        model.fit(X_train.iloc[tr_idx], y_train_log.iloc[tr_idx])
        pred = np.expm1(model.predict(X_train.iloc[val_idx]))
        true = np.expm1(y_train_log.iloc[val_idx])
        m = evaluate(true, pred)
        fold_metrics.append(m)
        print(f"  Fold {fold + 1}: R2={m['r2']:.4f}, MAE={m['mae']:.1f}, MAPE={m['mape']:.1f}%")
    return {
        "avg_r2": float(np.mean([m['r2'] for m in fold_metrics])),
        "avg_mape": float(np.mean([m['mape'] for m in fold_metrics])),
        "folds": fold_metrics,
    }


def train_test_eval(name, model_cls, params, X_train, y_train_log, X_test, y_test_log):
    model = model_cls(**params)
    cv = cross_validate(model_cls, params, X_train, y_train_log)
    print(f"\n[CV] {name} 5折平均: R2={cv['avg_r2']:.4f}, MAPE={cv['avg_mape']:.1f}%")

    model.fit(X_train, y_train_log)
    test_pred = np.expm1(model.predict(X_test))
    test_true = np.expm1(y_test_log)
    test_m = evaluate(test_true, test_pred)
    print(f"[TEST] {name} 独立测试集:", end=" ")
    print_metrics("", test_m)
    return model, {"cv": cv, "test": test_m}


def write_comparison_report(results: dict, sample_count: int, feature_count: int):
    DOCS_DIR.mkdir(exist_ok=True)
    lines = [
        "# 模型对比报告",
        "",
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"样本数: {sample_count} | 特征数: {feature_count}",
        "",
        "| 模型 | CV R² | CV MAPE | 测试 R² | 测试 MAE | 测试 MAPE |",
        "|------|-------|---------|---------|----------|-----------|",
    ]
    for name, res in results.items():
        cv = res["cv"]
        test = res["test"]
        lines.append(
            f"| {name} | {cv['avg_r2']:.4f} | {cv['avg_mape']:.1f}% | "
            f"{test['r2']:.4f} | {test['mae']:.1f} | {test['mape']:.1f}% |"
        )

    if len(results) > 1:
        best = max(results, key=lambda k: results[k]["test"]["r2"])
        lines.extend(["", f"**推荐模型**: {best}（测试集 R² 最高）"])

    COMPARISON_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[OK] 对比报告已保存: {COMPARISON_REPORT}")


def main():
    if not FEATURE_CSV.exists():
        print("[ERR] 请先运行 step2")
        return

    df = pd.read_csv(FEATURE_CSV)
    y = df['月销量']
    X = df.drop(columns=['月销量'])
    y_log = np.log1p(y)

    print("=" * 60)
    print("[INFO] 训练数据概览")
    print("=" * 60)
    print(f"样本数: {len(y)}")
    print(f"特征数: {len(X.columns)}")
    print(f"模型模式: {MODEL_MODE}")
    print(f"月销量: 均值={y.mean():.0f}, 中位数={y.median():.0f}, "
          f"最小={y.min():.0f}, 最大={y.max():.0f}")
    print("=" * 60)

    X_train, X_test, y_train_log, y_test_log = train_test_split(
        X, y_log, test_size=0.2, random_state=42
    )
    y_test = np.expm1(y_test_log)

    baseline_pred = np.full(len(y_test), np.expm1(y_train_log).mean())
    baseline_m = evaluate(y_test, baseline_pred)
    print("\n[BASE] 基线（预测均值）在测试集:", end=" ")
    print_metrics("", baseline_m)

    results = {}
    models = {}

    if MODEL_MODE in ("lgb", "both"):
        m, res = train_test_eval("LightGBM", lgb.LGBMRegressor, LGB_PARAMS,
                                 X_train, y_train_log, X_test, y_test_log)
        results["LightGBM"] = res
        models["LightGBM"] = m

    if MODEL_MODE in ("rf", "both"):
        m, res = train_test_eval("RandomForest", RandomForestRegressor, RF_PARAMS,
                                 X_train, y_train_log, X_test, y_test_log)
        results["RandomForest"] = res
        models["RandomForest"] = m

    if not models:
        print(f"[ERR] 无效的 MODEL_MODE: {MODEL_MODE}")
        return

    if len(models) == 1:
        best_name = next(iter(models))
    else:
        best_name = max(results, key=lambda k: results[k]["test"]["r2"])
        print(f"\n[BEST] {best_name} 测试 R2={results[best_name]['test']['r2']:.4f}")

    final_model = models[best_name]
    final_model.fit(X, y_log)
    joblib.dump(final_model, MODEL_PATH)

    with open(FEATURE_NAMES_PATH, 'w', encoding='utf-8') as f:
        f.write('\n'.join(X.columns))

    importance = pd.Series(
        final_model.feature_importances_, index=X.columns
    ).sort_values(ascending=False)
    print(f"\n[TOP] {best_name} 特征重要性 Top10:")
    for name, score in importance.head(10).items():
        print(f"  {name}: {score:.0f}")

    meta = {
        "target_transform": "log1p",
        "model_type": best_name,
        "model_mode": MODEL_MODE,
        "comparison": {
            name: {
                "cv_avg_r2": round(res["cv"]["avg_r2"], 4),
                "cv_avg_mape": round(res["cv"]["avg_mape"], 2),
                "test_r2": round(res["test"]["r2"], 4),
                "test_mae": round(res["test"]["mae"], 1),
                "test_mape": round(res["test"]["mape"], 2),
            }
            for name, res in results.items()
        },
        "feature_count": len(X.columns),
        "sample_count": len(y),
    }
    with open(MODEL_META_PATH, 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    write_comparison_report(results, len(y), len(X.columns))

    print(f"\n[OK] 模型已保存: {MODEL_PATH}")
    print(f"[OK] 特征名已保存: {FEATURE_NAMES_PATH}")
    print(f"[OK] 元信息已保存: {MODEL_META_PATH}")


if __name__ == "__main__":
    main()
