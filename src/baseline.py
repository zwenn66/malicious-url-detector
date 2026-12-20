"""基线模型训练脚本（v0.1）

只使用 URL 词法与结构特征，作为后续"词法特征 + 域名时序特征"消融实验的对照组 A。

关键设计：按域名分组划分（GroupShuffleSplit），保证同一域名的 URL 不会同时出现在
训练集和测试集，避免同域名样本泄露导致指标虚高。

用法：
    python src/baseline.py
    python src/baseline.py --cv        # 额外跑 5 折 StratifiedGroupKFold，报均值±方差
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from features import FEATURE_NAMES, extract_features, to_vector

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULT_DIR = PROJECT_ROOT / "results"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

METRIC_KEYS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def build_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feats = [extract_features(u) for u in df["url"].tolist()]
    X = np.asarray([to_vector(f) for f in feats], dtype=float)
    y = df["label"].to_numpy(dtype=int)
    groups = df["domain"].to_numpy()
    return X, y, groups


def make_models() -> dict:
    """返回 {名称: 模型}。两个树模型都固定 random_state，保证可复现。"""
    models: dict = {}

    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.9, colsample_bytree=0.9,
            eval_metric="logloss", random_state=42, n_jobs=-1,
        )
    except ImportError:
        print("[警告] 未安装 xgboost，跳过")

    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(
            n_estimators=300, num_leaves=31, learning_rate=0.1,
            subsample=0.9, colsample_bytree=0.9,
            random_state=42, n_jobs=-1, verbose=-1,
        )
    except ImportError:
        print("[警告] 未安装 lightgbm，跳过")

    from sklearn.ensemble import RandomForestClassifier
    models["RandomForest"] = RandomForestClassifier(
        n_estimators=200, max_depth=None, random_state=42, n_jobs=-1
    )

    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    models["LogisticRegression"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, random_state=42)),
    ])
    return models


def evaluate(model, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, prob),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default=str(DATA_DIR / "dataset.csv"))
    ap.add_argument("--test-size", type=float, default=0.3)
    ap.add_argument("--cv", action="store_true", help="额外跑 5 折按域名分组交叉验证")
    ap.add_argument("--tag", type=str, default="A_lexical_only", help="实验组标签")
    args = ap.parse_args()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data, encoding="utf-8-sig")
    print(f"[数据] {len(df)} 条样本，{df['domain'].nunique()} 个唯一域名")
    print(f"       恶意 {int((df.label == 1).sum())} 条 / 良性 {int((df.label == 0).sum())} 条")

    X, y, groups = build_matrix(df)
    print(f"[特征] {len(FEATURE_NAMES)} 维：{', '.join(FEATURE_NAMES)}")

    gss = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))
    X_tr, X_te, y_tr, y_te = X[train_idx], X[test_idx], y[train_idx], y[test_idx]
    # 检查分组划分是否真的隔离了域名
    overlap = set(groups[train_idx]) & set(groups[test_idx])
    print(f"[划分] 训练 {len(train_idx)} / 测试 {len(test_idx)} / 域名重叠 {len(overlap)}")

    rows = []
    report_lines = [
        "=" * 70,
        f"实验组：{args.tag}",
        f"特征数：{len(FEATURE_NAMES)}   样本数：{len(df)}   唯一域名：{df['domain'].nunique()}",
        f"划分方式：GroupShuffleSplit(test_size={args.test_size})  域名重叠：{len(overlap)}",
        "=" * 70,
    ]

    for name, model in make_models().items():
        print(f"\n--- 训练 {name} ---")
        model.fit(X_tr, y_tr)
        m = evaluate(model, X_te, y_te)
        rows.append({"model": name, "tag": args.tag,
                     **{k: round(m[k], 4) for k in METRIC_KEYS}})
        print(f"  Acc={m['accuracy']:.4f}  P={m['precision']:.4f}  "
              f"R={m['recall']:.4f}  F1={m['f1']:.4f}  AUC={m['roc_auc']:.4f}")
        print(f"  混淆矩阵 {m['confusion_matrix']}")
        report_lines.append(
            f"\n{name}\n  准确率 {m['accuracy']:.4f} | 精确率 {m['precision']:.4f} | "
            f"召回率 {m['recall']:.4f} | F1 {m['f1']:.4f} | AUC {m['roc_auc']:.4f}\n"
            f"  混淆矩阵 {m['confusion_matrix']}"
        )
        joblib.dump(model, OUTPUT_DIR / f"model_{args.tag}_{name}.pkl")

    # 交叉验证：报均值与标准差，论文里这比单次划分可信得多
    if args.cv:
        print("\n--- 5 折 StratifiedGroupKFold 交叉验证 ---")
        cv_rows = []
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        for name, model in make_models().items():
            fold_metrics = {k: [] for k in METRIC_KEYS}
            for i, (tr, te) in enumerate(sgkf.split(X, y, groups), 1):
                model.fit(X[tr], y[tr])
                m = evaluate(model, X[te], y[te])
                for k in METRIC_KEYS:
                    fold_metrics[k].append(m[k])
            row = {"model": name, "tag": args.tag + "_cv5"}
            for k in METRIC_KEYS:
                row[k] = round(float(np.mean(fold_metrics[k])), 4)
                row[k + "_std"] = round(float(np.std(fold_metrics[k])), 4)
            cv_rows.append(row)
            print(f"  {name}: " + "  ".join(
                f"{k}={row[k]:.4f}±{row[k+'_std']:.4f}" for k in METRIC_KEYS))
        pd.DataFrame(cv_rows).to_csv(RESULT_DIR / f"cv_{args.tag}.csv",
                                     index=False, encoding="utf-8-sig")
        report_lines.append("\n[5 折交叉验证]\n" + pd.DataFrame(cv_rows).to_string(index=False))

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(RESULT_DIR / f"metrics_{args.tag}.csv", index=False, encoding="utf-8-sig")
    (RESULT_DIR / f"report_{args.tag}.txt").write_text(
        "\n".join(report_lines), encoding="utf-8")
    (OUTPUT_DIR / "feature_names.json").write_text(
        json.dumps(FEATURE_NAMES, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[保存] results/metrics_{args.tag}.csv")
    print(f"[保存] results/report_{args.tag}.txt")
    print(f"[保存] outputs/model_{args.tag}_*.pkl")


if __name__ == "__main__":
    main()
