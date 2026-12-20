"""消融实验：URL 词法特征 vs 词法 + 域名生命周期时序特征（v0.2）

对照设置：
  A 组：27 维词法 / 结构特征（与 v0.1 的基线完全一致）
  B 组：A 组 + 10 维域名生命周期时序特征

三个关键控制点（论文方法章节要写清楚）：
  1. 两组用**同一组划分索引**，保证训练/测试样本完全对齐，差异只来自特征；
  2. 除了全量测试集，**额外报告"可查到 WHOIS 的子集"上的指标**——
     恶意域名因被封禁下架而查不到注册时间，缺失指示本身带着类别信息，
     若只看全量指标，模型可能靠"查不到就是恶意"刷分，测不出时序特征的真实增益；
  3. 保留 5 折按域名分组交叉验证，报告均值 ± 标准差。

用法：
    python src/ablation.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from baseline import METRIC_KEYS, evaluate, make_models
from features import FEATURE_NAMES, extract_features, to_vector
from features_temporal import TEMPORAL_FEATURES, build_matrix

from sklearn.metrics import average_precision_score, roc_curve


def extra_metrics(model, X, y_true) -> dict:
    """低误报率下的召回率 + PR-AUC：安全场景实际关心的是这个工作点。"""
    prob = model.predict_proba(X)[:, 1]
    fpr, tpr, _ = roc_curve(y_true, prob)
    out = {"pr_auc": round(float(average_precision_score(y_true, prob)), 4)}
    for target in (0.001, 0.01):
        idx = np.searchsorted(fpr, target)
        idx = min(idx, len(tpr) - 1)
        out[f"recall@fpr{target}"] = round(float(tpr[idx]), 4)
    return out

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULT_DIR = PROJECT_ROOT / "results"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def lexical_matrix(df: pd.DataFrame) -> np.ndarray:
    feats = [extract_features(u) for u in df["url"].tolist()]
    return np.asarray([to_vector(f) for f in feats], dtype=float)


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_DIR / "dataset.csv", encoding="utf-8-sig")
    y = df["label"].to_numpy(dtype=int)
    groups = df["domain"].to_numpy()

    X_lex = lexical_matrix(df)
    temp = build_matrix(df)
    X_all = np.hstack([X_lex, temp.to_numpy(dtype=float)])

    coverage = float(temp["has_whois"].mean())
    cov_mal = float(temp.loc[y == 1, "has_whois"].mean())
    cov_ben = float(temp.loc[y == 0, "has_whois"].mean())

    print(f"[数据] {len(df)} 条样本，{df['domain'].nunique()} 个唯一域名")
    print(f"[覆盖] 全部 {coverage:.2%} | 恶意 {cov_mal:.2%} | 良性 {cov_ben:.2%}")

    # 统一划分
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    tr, te = next(splitter.split(X_lex, y, groups))
    avail = temp["has_whois"].to_numpy() == 1
    eval_mask = np.zeros(len(df), dtype=bool)
    eval_mask[te] = True
    eval_mask &= avail            # 测试集中"可查到 WHOIS"的子集
    print(f"[划分] 训练 {len(tr)} / 测试 {len(te)} / 可评估子集 {int(eval_mask.sum())}")

    settings = [
        ("A_lexical", X_lex, FEATURE_NAMES),
        ("B_lexical_temporal", X_all, FEATURE_NAMES + TEMPORAL_FEATURES),
        ("C_temporal_only", temp.to_numpy(dtype=float), TEMPORAL_FEATURES),
    ]

    rows = []
    for name, X, fnames in settings:
        print(f"\n===== 实验组 {name}（{len(fnames)} 维）=====")
        for mname, model in make_models().items():
            model.fit(X[tr], y[tr])
            full = evaluate(model, X[te], y[te])
            rows.append({"setting": name, "model": mname, "eval_set": "full",
                         "n": int(len(te)),
                         **{k: round(full[k], 4) for k in METRIC_KEYS},
                         **extra_metrics(model, X[te], y[te])})

            if int(eval_mask.sum()) > 50:
                sub = evaluate(model, X[eval_mask], y[eval_mask])
                rows.append({"setting": name, "model": mname, "eval_set": "whois_available",
                             "n": int(eval_mask.sum()),
                             **{k: round(sub[k], 4) for k in METRIC_KEYS},
                             **extra_metrics(model, X[eval_mask], y[eval_mask])})
            print(f"  {mname:<19} 全量 F1={full['f1']:.4f} AUC={full['roc_auc']:.4f}"
                  + (f" | 子集 F1={rows[-1]['f1']:.4f} AUC={rows[-1]['roc_auc']:.4f}"
                     f" PR-AUC={rows[-1]['pr_auc']:.4f}"
                     if rows[-1]["eval_set"] == "whois_available" else ""))

    result_df = pd.DataFrame(rows)
    result_df.to_csv(RESULT_DIR / "ablation_A_vs_B.csv", index=False, encoding="utf-8-sig")

    # 5 折按域名分组交叉验证（只在 WHOIS 可评估子集上跑，避免缺失指示泄漏）
    print("\n===== 5 折交叉验证（WHOIS 可查子集）=====")
    sub_idx = np.where(avail)[0]
    Xs_all, ys, gs = X_all[sub_idx], y[sub_idx], groups[sub_idx]
    Xs_lex = X_lex[sub_idx]
    cv_rows = []
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    if len(set(ys)) == 2 and len(sub_idx) > 200:
        for name, X in (("A_lexical", Xs_lex), ("B_lexical_temporal", Xs_all)):
            for mname, model in make_models().items():
                fold = {k: [] for k in METRIC_KEYS}
                for tr_i, te_i in sgkf.split(X, ys, gs):
                    model.fit(X[tr_i], ys[tr_i])
                    m = evaluate(model, X[te_i], ys[te_i])
                    for k in METRIC_KEYS:
                        fold[k].append(m[k])
                row = {"setting": name, "model": mname, "n": len(sub_idx)}
                for k in METRIC_KEYS:
                    row[k] = round(float(np.mean(fold[k])), 4)
                    row[k + "_std"] = round(float(np.std(fold[k])), 4)
                cv_rows.append(row)
                print(f"  {name:<20}{mname:<19}" + "  ".join(
                    f"{k}={row[k]:.4f}±{row[k+'_std']:.4f}" for k in ("f1", "roc_auc")))
    else:
        print("  可评估样本不足，跳过交叉验证")
    if cv_rows:
        pd.DataFrame(cv_rows).to_csv(RESULT_DIR / "ablation_A_vs_B_cv5.csv",
                                     index=False, encoding="utf-8-sig")

    # 增量对比表：同模型、同评估集下 B 相对 A 的变化
    print("\n===== 增益对比 =====")
    gain_rows = []
    for eval_set in ("full", "whois_available"):
        for mname in sorted(result_df["model"].unique()):
            a = result_df[(result_df.setting == "A_lexical") &
                          (result_df.model == mname) & (result_df.eval_set == eval_set)]
            b = result_df[(result_df.setting == "B_lexical_temporal") &
                          (result_df.model == mname) & (result_df.eval_set == eval_set)]
            if a.empty or b.empty:
                continue
            row = {"eval_set": eval_set, "model": mname}
            for k in METRIC_KEYS:
                row[f"{k}_A"] = float(a.iloc[0][k])
                row[f"{k}_B"] = float(b.iloc[0][k])
                row[f"{k}_delta"] = round(float(b.iloc[0][k]) - float(a.iloc[0][k]), 4)
            gain_rows.append(row)
            print(f"  {eval_set:<16}{mname:<19}"
                  f"F1 {row['f1_A']:.4f} → {row['f1_B']:.4f} ({row['f1_delta']:+.4f})   "
                  f"AUC {row['roc_auc_A']:.4f} → {row['roc_auc_B']:.4f} ({row['roc_auc_delta']:+.4f})")
    gain_df = pd.DataFrame(gain_rows)
    gain_df.to_csv(RESULT_DIR / "ablation_gain.csv", index=False, encoding="utf-8-sig")

    meta = {
        "n_samples": int(len(df)),
        "n_domains": int(df["domain"].nunique()),
        "whois_coverage": round(coverage, 4),
        "whois_coverage_malicious": round(cov_mal, 4),
        "whois_coverage_benign": round(cov_ben, 4),
        "n_test": int(len(te)),
        "n_eval_subset": int(eval_mask.sum()),
        "feature_names": FEATURE_NAMES + TEMPORAL_FEATURES,
    }
    (OUTPUT_DIR / "ablation_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n[保存] results/ablation_A_vs_B.csv, ablation_A_vs_B_cv5.csv, ablation_gain.csv")
    print("[保存] outputs/ablation_meta.json")


if __name__ == "__main__":
    main()
