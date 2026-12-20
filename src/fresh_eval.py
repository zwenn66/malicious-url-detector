"""新鲜钓鱼样本上的泛化评估（v0.2 补充实验）

问题背景：
主数据集里的恶意样本来自长期累积的活跃链接库，域名中位年龄约 11.6 年，
远不符合"钓鱼域名多为新注册"这一现实规律，导致域名时序特征测不出价值。

本实验换一个更贴近真实检测时点的评估集：
  恶意：OpenPhish 当前 feed（当天在线的钓鱼 URL）
  良性：主数据集良性样本中随机抽取等量
用主数据集训练好的 A / B 两组模型直接预测该集合，比较低误报率下的召回率。

用法：
    python src/fresh_eval.py
"""

from __future__ import annotations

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


def metrics_at(model, X, y) -> dict:
    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= 0.5).astype(int)
    fpr, tpr, thr = roc_curve(y, prob)
    out = {
        "auc": round(float(roc_auc_score(y, prob)), 4),
        "pr_auc": round(float(average_precision_score(y, prob)), 4),
        "f1@0.5": round(float(f1_score(y, pred)), 4),
    }
    for target in (0.01, 0.05):
        i = min(int(np.searchsorted(fpr, target)), len(tpr) - 1)
        out[f"recall@fpr{target}"] = round(float(tpr[i]), 4)
        out[f"thr@fpr{target}"] = round(float(thr[i]), 4)
    return out


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- 1. 构造评估集 ----------
    df = pd.read_csv(DATA_DIR / "dataset.csv", encoding="utf-8-sig")
    fresh_urls = load_fresh_malicious()

    rnd = random.Random(7)
    benign_df = df[df.label == 0].sample(n=min(len(fresh_urls), int((df.label == 0).sum())),
                                        random_state=7)
    eval_df = pd.DataFrame(
        [{"url": u, "label": 1, "domain": get_domain(u), "collect_date": df["collect_date"].iloc[0]}
         for u in fresh_urls] +
        [{"url": r["url"], "label": 0, "domain": r["domain"], "collect_date": r["collect_date"]}
         for _, r in benign_df.iterrows()]
    ).reset_index(drop=True)
    print(f"[评估集] {len(eval_df)} 条（恶意 {int((eval_df.label == 1).sum())}"
          f" / 良性 {int((eval_df.label == 0).sum())}）")

    ensure_whois(eval_df["domain"].tolist())

    # ---------- 2. 特征 ----------
    X_lex = np.asarray([to_vector(extract_features(u)) for u in eval_df["url"]], dtype=float)
    temp = build_matrix(eval_df)
    X_all = np.hstack([X_lex, temp.to_numpy(dtype=float)])
    y = eval_df["label"].to_numpy(dtype=int)

    mal = eval_df[y == 1]
    mal_age = temp.loc[y == 1, "age_days"]
    print(f"[新鲜恶意] WHOIS 覆盖 {temp.loc[y == 1, 'has_whois'].mean():.2%}"
          f"，中位年龄 {mal_age[mal_age >= 0].median() if (mal_age >= 0).any() else -1:.0f} 天"
          f"，90 天内新注册占比 {(mal_age.between(0, 90)).mean():.2%}")

    # ---------- 3. 用主数据集训练，评估该集合 ----------
    X_tr_lex = np.asarray([to_vector(extract_features(u)) for u in df["url"]], dtype=float)
    temp_tr = build_matrix(df)
    X_tr_all = np.hstack([X_tr_lex, temp_tr.to_numpy(dtype=float)])
    y_tr = df["label"].to_numpy(dtype=int)
    tr, _ = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
                 .split(X_tr_lex, y_tr, df["domain"].to_numpy()))

    rows = []
    for setting, Xtr, Xev, n_feat in (("A_lexical", X_tr_lex[tr], X_lex, len(FEATURE_NAMES)),
                                     ("B_lexical_temporal", X_tr_all[tr], X_all,
                                      len(FEATURE_NAMES) + len(TEMPORAL_FEATURES))):
        for mname, model in make_models().items():
            model.fit(Xtr, y_tr[tr])
            m = metrics_at(model, Xev, y)
            rows.append({"setting": setting, "model": mname, "n_features": n_feat, **m})
            print(f"  {setting:<20}{mname:<19}AUC={m['auc']:.4f}  "
                  f"recall@FPR1%={m['recall@fpr0.01']:.4f}  recall@FPR5%={m['recall@fpr0.05']:.4f}")

    out = pd.DataFrame(rows)
    out.to_csv(RESULT_DIR / "fresh_eval.csv", index=False, encoding="utf-8-sig")
    print("\n[保存] results/fresh_eval.csv")


if __name__ == "__main__":
    main()
