"""论文配图生成（v0.2）

输出到 outputs/figures/：
  fig1_metrics_compare.png   A/B 两组指标对比柱状图
  fig2_roc_compare.png       A/B 两组 ROC 曲线对比（WHOIS 可查子集）
  fig3_feature_importance.png  B 组特征重要性（含时序特征）

用法：
    python src/plot_results.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import GroupShuffleSplit

from baseline import make_models
from features import FEATURE_NAMES, extract_features, to_vector
from features_temporal import TEMPORAL_FEATURES, build_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULT_DIR = PROJECT_ROOT / "results"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_DIR / "dataset.csv", encoding="utf-8-sig")
    y = df["label"].to_numpy(dtype=int)
    groups = df["domain"].to_numpy()

    X_lex = np.asarray([to_vector(extract_features(u)) for u in df["url"]], dtype=float)
    temp = build_matrix(df)
    X_all = np.hstack([X_lex, temp.to_numpy(dtype=float)])
    avail = temp["has_whois"].to_numpy() == 1

    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
                  .split(X_lex, y, groups))
    mask = np.zeros(len(df), dtype=bool)
    mask[te] = True
    mask &= avail
    names = FEATURE_NAMES + TEMPORAL_FEATURES

    # ---------- 图 1：指标对比 ----------
    gain_path = RESULT_DIR / "ablation_gain.csv"
    if gain_path.exists():
        gain = pd.read_csv(gain_path, encoding="utf-8-sig")
        sub = gain[gain["eval_set"] == "whois_available"]
        metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
        labels = ["准确率", "精确率", "召回率", "F1", "AUC"]
        x = np.arange(len(metrics))
        w = 0.35
        fig, ax = plt.subplots(figsize=(8, 4.2))
        for i, (_, row) in enumerate(sub.iterrows()):
            offset = (i - (len(sub) - 1) / 2) * w
            ax.bar(x + offset, [row[f"{m}_A"] for m in metrics], w,
                   label=f"{row['model']} · A 组（仅词法）", alpha=0.75)
            ax.bar(x + offset + w, [row[f"{m}_B"] for m in metrics], w,
                   label=f"{row['model']} · B 组（+时序）", alpha=0.95)
        ax.set_xticks(x + w / 2)
        ax.set_xticklabels(labels)
        ax.set_ylim(0.5, 1.0)
        ax.set_ylabel("指标值")
        ax.set_title("词法特征 vs 加入域名时序特征（WHOIS 可查子集）")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(axis="y", ls=":", alpha=0.4)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig1_metrics_compare.png")
        plt.close(fig)
        print("[图] fig1_metrics_compare.png")

    # ---------- 图 2：ROC 曲线 ----------
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for name, X, color in (("A 组：仅词法特征", X_lex, "#7f8fa6"),
                           ("B 组：词法 + 域名时序特征", X_all, "#c0392b")):
        model = make_models()["XGBoost"]
        model.fit(X[tr], y[tr])
        prob = model.predict_proba(X[mask])[:, 1]
        fpr, tpr, _ = roc_curve(y[mask], prob)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{name}  AUC={auc(fpr, tpr):.4f}")
    ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1)
    ax.set_xlabel("假阳性率 FPR")
    ax.set_ylabel("真阳性率 TPR")
    ax.set_title("ROC 曲线对比（XGBoost，WHOIS 可查子集）")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(ls=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_roc_compare.png")
    plt.close(fig)
    print("[图] fig2_roc_compare.png")

    # ---------- 图 3：B 组特征重要性 ----------
    model = make_models()["XGBoost"]
    model.fit(X_all[tr], y[tr])
    imp = model.feature_importances_
    order = np.argsort(imp)[::-1][:18]
    fig, ax = plt.subplots(figsize=(7, 5.2))
    colors = ["#c0392b" if names[i] in TEMPORAL_FEATURES else "#5b7c99" for i in order][::-1]
    ax.barh([names[i] for i in order][::-1], [imp[i] for i in order][::-1], color=colors)
    ax.set_xlabel("重要性（gain）")
    ax.set_title("XGBoost 特征重要性 Top18（红色为新增域名时序特征）")
    ax.grid(axis="x", ls=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_feature_importance.png")
    plt.close(fig)
    print("[图] fig3_feature_importance.png")
    print(f"[目录] {FIG_DIR}")


if __name__ == "__main__":
    main()
