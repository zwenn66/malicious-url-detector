"""新鲜钓鱼样本上的泛化评估（v0.2 补充实验）

问题背景：
主数据集里的恶意样本来自长期累积的活跃链接库，域名中位年龄约 11.6 年，
远不符合"钓鱼域名多为新注册"这一现实规律，导致域名时序特征测不出价值。

本实验换一个更贴近真实检测时点的评估集：
  恶意：OpenPhish 当前 feed（当天在线的钓鱼 URL）
  良性：主数据集良性样本中随机抽取等量
用主数据集训练好的 A / B 两组模型直接预测该集合，比较低误报率下的召回率。

用法：
    python src/fresh_eval.py            # 离线：不补查 WHOIS（缺失按哨兵值处理）
    python src/fresh_eval.py --fetch-whois  # 显式允许按唯一域名补查 WHOIS

方法学修正（v0.3）：
  - 良性样本只从按域名分组划分的测试集抽取，不再从全数据集抽（避免训练泄漏）；
  - 新鲜恶意样本排除与训练集重叠的 URL 与域名；
  - recall@FPR 阈值在训练集内部验证集上确定，不在评估集 ROC 上选阈值，
    并报告该阈值在评估集上的实际 FPR。
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit

from baseline import make_models
from features import FEATURE_NAMES, extract_features, get_domain, to_vector
from features_temporal import TEMPORAL_FEATURES, build_matrix, load_whois
from whois_features import append_cache, fetch_one

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULT_DIR = PROJECT_ROOT / "results"
RAW_DIR = DATA_DIR / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def load_fresh_malicious() -> list[str]:
    path = RAW_DIR / "openphish_feed.txt"
    if not path.exists():
        raise FileNotFoundError("缺少 openphish feed，请先运行 build_dataset.py 或手动下载")
    urls = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if ln.strip().startswith("http")]
    print(f"[新鲜恶意] OpenPhish 当前 feed {len(urls)} 条 URL")
    return urls


def ensure_whois(domains: list[str]) -> None:
    """给评估集域名补查 WHOIS（已缓存的跳过）。"""
    cache = load_whois()
    todo = [d for d in dict.fromkeys(domains) if d not in cache or cache[d].get("status") == "error"]
    print(f"[WHOIS] 需补查 {len(todo)} 个域名")
    for d in todo:
        rec = fetch_one(d)
        append_cache(rec)


def threshold_at_fpr(y_true, prob, target) -> float:
    """在验证集上选满足 FPR<=target 的最低阈值。"""
    fpr, _, thr = roc_curve(y_true, prob)
    ok = np.where(fpr <= target)[0]
    return float(thr[ok[-1]]) if len(ok) else float(thr[0])


def metrics_at(model, X, y, thresholds: dict) -> dict:
    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= 0.5).astype(int)
    out = {
        "auc": round(float(roc_auc_score(y, prob)), 4),
        "pr_auc": round(float(average_precision_score(y, prob)), 4),
        "f1@0.5": round(float(f1_score(y, pred)), 4),
    }
    for target, thr in thresholds.items():
        pred_thr = (prob >= thr).astype(int)
        out[f"recall@fpr{target}"] = round(float(pred_thr[y == 1].mean()), 4)
        out[f"actual_fpr@{target}"] = round(float(pred_thr[y == 0].mean()), 4)
        out[f"thr@fpr{target}"] = round(float(thr), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-whois", action="store_true",
                    help="允许按唯一域名补查 WHOIS（默认离线，只用已有缓存）")
    args = ap.parse_args()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_DIR / "dataset.csv", encoding="utf-8-sig")
    y_all = df["label"].to_numpy(dtype=int)
    groups = df["domain"].to_numpy()
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
                  .split(df, y_all, groups))
    train_urls = set(df.iloc[tr]["url"])
    train_domains = set(groups[tr])

    # ---------- 1. 构造评估集（无泄漏） ----------
    fresh_urls = load_fresh_malicious()
    fresh_urls = [u for u in dict.fromkeys(fresh_urls)
                  if u not in train_urls and get_domain(u) not in train_domains]
    print(f"[新鲜恶意] 排除训练集 URL/域名重叠后 {len(fresh_urls)} 条")
    # 良性只从测试划分抽取（域名与训练集天然不重叠）
    benign_pool = df.iloc[te]
    benign_pool = benign_pool[benign_pool.label == 0]
    benign_df = benign_pool.sample(
        n=min(len(fresh_urls), len(benign_pool)), random_state=7)
    eval_df = pd.DataFrame(
        [{"url": u, "label": 1, "domain": get_domain(u),
          "collect_date": df["collect_date"].max()}
         for u in fresh_urls] +
        [{"url": r["url"], "label": 0, "domain": r["domain"],
          "collect_date": r["collect_date"]}
         for _, r in benign_df.iterrows()]
    ).reset_index(drop=True)
    print(f"[评估集] {len(eval_df)} 条（恶意 {int((eval_df.label == 1).sum())}"
          f" / 良性 {int((eval_df.label == 0).sum())}）")

    if args.fetch_whois:
        ensure_whois(eval_df["domain"].tolist())
    else:
        print("[WHOIS] 离线模式：只用已有缓存，未缓存域名按缺失处理")

    # ---------- 2. 特征 ----------
    X_lex = np.asarray([to_vector(extract_features(u)) for u in eval_df["url"]], dtype=float)
    temp = build_matrix(eval_df)
    X_all = np.hstack([X_lex, temp.to_numpy(dtype=float)])
    y = eval_df["label"].to_numpy(dtype=int)

    mal_age = temp.loc[y == 1, "age_days"]
    print(f"[新鲜恶意] WHOIS 覆盖 {temp.loc[y == 1, 'has_whois'].mean():.2%}"
          f"，中位年龄 {mal_age[mal_age >= 0].median() if (mal_age >= 0).any() else -1:.0f} 天"
          f"，90 天内新注册占比 {(mal_age.between(0, 90)).mean():.2%}")

    # ---------- 3. 训练 + 验证集定阈值 + 评估 ----------
    X_tr_lex = np.asarray([to_vector(extract_features(u)) for u in df["url"]], dtype=float)
    temp_tr = build_matrix(df)
    X_tr_all = np.hstack([X_tr_lex, temp_tr.to_numpy(dtype=float)])
    # 训练集内部验证划分（分组），仅用于定阈值
    sub_tr, sub_val = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
                           .split(df.iloc[tr], y_all[tr], groups[tr]))
    val_idx = tr[sub_val]

    from sklearn.base import clone
    rows = []
    for setting, Xfull, Xev, n_feat in (("A_lexical", X_tr_lex, X_lex, len(FEATURE_NAMES)),
                                        ("B_lexical_temporal", X_tr_all, X_all,
                                         len(FEATURE_NAMES) + len(TEMPORAL_FEATURES))):
        for mname, proto in make_models().items():
            m_val = clone(proto).fit(Xfull[tr[sub_tr]], y_all[tr[sub_tr]])
            val_prob = m_val.predict_proba(Xfull[val_idx])[:, 1]
            thresholds = {t: threshold_at_fpr(y_all[val_idx], val_prob, t)
                          for t in (0.01, 0.05)}
            model = clone(proto).fit(Xfull[tr], y_all[tr])
            m = metrics_at(model, Xev, y, thresholds)
            rows.append({"setting": setting, "model": mname, "n_features": n_feat, **m})
            print(f"  {setting:<20}{mname:<19}AUC={m['auc']:.4f}  "
                  f"recall@FPR1%={m['recall@fpr0.01']:.4f}"
                  f"(实际FPR {m['actual_fpr@0.01']:.4f})")

    out = pd.DataFrame(rows)
    out.to_csv(RESULT_DIR / "fresh_eval.csv", index=False, encoding="utf-8-sig")
    print("[保存] results/fresh_eval.csv")


if __name__ == "__main__":
    main()
