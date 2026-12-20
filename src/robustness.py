"""v0.3 混淆鲁棒性评估：URL 规范化前后对比（纯离线）

设计：
  - 与 v0.2 相同的按域名分组划分（GroupShuffleSplit, test_size=0.3, seed=42），
    训练/测试域名重叠为 0；模型只在干净训练集上训练。
  - 混淆变换只施加在测试集 URL 上，均为标签保持变换（不改变真实主机与资源）：
    百分号编码、双层编码、@ 伪装、点段/双斜杠、主机大小写+尾点+默认端口、
    片段填充、查询参数填充、关键词编码。
    同形字（homoglyph）替换会改变实际注册域名、短链接替换会改变目标，
    均非标签保持变换，故不纳入，论文中说明。
  - 特征组：raw 词法(27) / normalized 词法(27) / raw+normalized(54) /
    normalized+时序(37)。
  - recall@FPR=1% 的阈值在训练集内部的分组验证集上确定，
    不在测试/混淆集上调阈值；同时报告该阈值在测试集上的实际 FPR。

用法：
    python src/robustness.py
产出：
    results/robustness_v0.3.csv（逐变换 × 特征组 × 模型）
    results/robustness_v0.3_summary.csv（干净 vs 全部混淆汇总）
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit

from baseline import make_models
from features import FEATURE_NAMES, extract_features, to_vector
from features_temporal import TEMPORAL_FEATURES, build_matrix
from normalize import normalize_url

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULT_DIR = PROJECT_ROOT / "results"
SEED = 42


# ---------------------------------------------------------------- 混淆变换
def _split(url: str):
    return urlsplit(url if "://" in url else "http://" + url)


def t_percent_encode(url: str, rng: random.Random) -> str:
    p = _split(url)
    path = "".join(c if rng.random() < 0.5 else quote(c, safe="")
                   for c in (p.path or "/"))
    return urlunsplit((p.scheme, p.netloc, path, p.query, p.fragment))


def t_double_encode(url: str, rng: random.Random) -> str:
    p = _split(url)
    path = quote(quote(p.path or "/", safe="/"), safe="/%")
    return urlunsplit((p.scheme, p.netloc, path, p.query, p.fragment))


def t_at_injection(url: str, rng: random.Random) -> str:
    p = _split(url)
    decoy = rng.choice(["www.google.com", "www.microsoft.com", "login.bank.com"])
    return urlunsplit((p.scheme, f"{decoy}@{p.netloc}", p.path, p.query, p.fragment))


def t_dot_segments(url: str, rng: random.Random) -> str:
    p = _split(url)
    path = "/x/../" + (p.path or "/").lstrip("/")
    path = path.replace("/", "//", 1)
    return urlunsplit((p.scheme, p.netloc, path, p.query, p.fragment))


def t_host_case_port(url: str, rng: random.Random) -> str:
    p = _split(url)
    host = (p.hostname or "").upper() + "."
    port = 443 if p.scheme == "https" else 80
    return urlunsplit((p.scheme.upper(), f"{host}:{port}", p.path, p.query, p.fragment))


def t_fragment_padding(url: str, rng: random.Random) -> str:
    return url.split("#")[0] + "#login-verify-account-secure"


def t_query_padding(url: str, rng: random.Random) -> str:
    sep = "&" if "?" in url else "?"
    return url + f"{sep}utm_source=mail&utm_medium=email&ref=home"


def t_keyword_encode(url: str, rng: random.Random) -> str:
    out = url
    for kw in ("login", "verify", "account", "secure", "password", "update"):
        out = re.sub(kw, "".join(quote(c, safe="") for c in kw), out, flags=re.I)
    return out


TRANSFORMS = {
    "percent_encode": t_percent_encode,
    "double_encode": t_double_encode,
    "at_injection": t_at_injection,
    "dot_segments": t_dot_segments,
    "host_case_port": t_host_case_port,
    "fragment_padding": t_fragment_padding,
    "query_padding": t_query_padding,
    "keyword_encode": t_keyword_encode,
}


# ---------------------------------------------------------------- 特征矩阵
def lexical(urls, normalized: bool) -> np.ndarray:
    if normalized:
        urls = [normalize_url(u)["normalized"] for u in urls]
    return np.asarray([to_vector(extract_features(u)) for u in urls], dtype=float)


def feature_matrix(df: pd.DataFrame, urls, group: str, temporal: np.ndarray) -> np.ndarray:
    if group == "raw":
        return lexical(urls, False)
    if group == "normalized":
        return lexical(urls, True)
    if group == "raw+normalized":
        return np.hstack([lexical(urls, False), lexical(urls, True)])
    if group == "normalized+temporal":
        return np.hstack([lexical(urls, True), temporal])
    raise ValueError(group)


GROUPS = ["raw", "normalized", "raw+normalized", "normalized+temporal"]


def threshold_at_fpr(y_true, prob, target=0.01) -> float:
    fpr, _, thr = roc_curve(y_true, prob)
    ok = np.where(fpr <= target)[0]
    return float(thr[ok[-1]]) if len(ok) else float(thr[0])


def eval_metrics(y, prob, thr) -> dict:
    pred = (prob >= 0.5).astype(int)
    pred_thr = (prob >= thr).astype(int)
    neg = y == 0
    return {
        "f1@0.5": round(float(f1_score(y, pred, zero_division=0)), 4),
        "auc": round(float(roc_auc_score(y, prob)), 4),
        "pr_auc": round(float(average_precision_score(y, prob)), 4),
        "recall@thr_fpr1": round(float(pred_thr[y == 1].mean()), 4),
        "actual_fpr@thr": round(float(pred_thr[neg].mean()), 4),
    }


def main() -> None:
    df = pd.read_csv(DATA_DIR / "dataset.csv", encoding="utf-8-sig")
    y = df["label"].to_numpy(dtype=int)
    groups = df["domain"].to_numpy()
    temp = build_matrix(df).to_numpy(dtype=float)
    print(f"[数据] {len(df)} 条，{df['domain'].nunique()} 个域名，"
          f"WHOIS 覆盖 {np.mean(temp[:, 0] == 1):.2%}")

    tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=SEED)
                  .split(df, y, groups))
    overlap = set(groups[tr]) & set(groups[te])
    print(f"[划分] 训练 {len(tr)} / 测试 {len(te)} / 域名重叠 {len(overlap)}")
    assert not overlap

    # 训练集内部再分验证集（分组），仅用于定 recall@FPR=1% 阈值
    sub_tr, sub_val = next(GroupShuffleSplit(1, test_size=0.15, random_state=SEED)
                           .split(df.iloc[tr], y[tr], groups[tr]))
    val_idx = tr[sub_val]

    test_df = df.iloc[te].reset_index(drop=True)
    y_te = y[te]
    rng = random.Random(SEED)
    obfuscated = {name: [fn(u, rng) for u in test_df["url"]]
                  for name, fn in TRANSFORMS.items()}
    # 全部混淆池：每条测试 URL 随机施加一种变换
    pooled = []
    for u in test_df["url"]:
        name = rng.choice(list(TRANSFORMS))
        pooled.append(TRANSFORMS[name](u, rng))

    models = {k: v for k, v in make_models().items()
              if k in ("XGBoost", "LightGBM", "RandomForest")}
    rows = []
    for group in GROUPS:
        X_tr = feature_matrix(df.iloc[tr], df.iloc[tr]["url"].tolist(), group, temp[tr])
        X_val = feature_matrix(df.iloc[val_idx], df.iloc[val_idx]["url"].tolist(),
                               group, temp[val_idx])
        X_clean = feature_matrix(test_df, test_df["url"].tolist(), group, temp[te])
        X_pool = feature_matrix(test_df, pooled, group, temp[te])
        X_by_t = {name: feature_matrix(test_df, urls, group, temp[te])
                  for name, urls in obfuscated.items()}
        for mname, proto in models.items():
            from sklearn.base import clone
            # 验证集定阈值（在子训练集上训练）
            m_val = clone(proto).fit(X_tr[np.isin(tr, tr[sub_tr])], y[tr[sub_tr]])
            thr = threshold_at_fpr(y[val_idx], m_val.predict_proba(X_val)[:, 1])
            # 全训练集重训后评估
            model = clone(proto).fit(X_tr, y[tr])
            for eval_name, X in [("clean", X_clean), ("obfuscated_pooled", X_pool),
                                 *[(f"obf:{k}", v) for k, v in X_by_t.items()]]:
                prob = model.predict_proba(X)[:, 1]
                rows.append({"feature_group": group, "model": mname,
                             "eval_set": eval_name, "n": len(y_te),
                             "threshold": round(thr, 4),
                             **eval_metrics(y_te, prob, thr)})
            print(f"[{group}/{mname}] thr={thr:.4f} done")

    out = pd.DataFrame(rows)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULT_DIR / "robustness_v0.3.csv", index=False, encoding="utf-8-sig")
    summary = out[out.eval_set.isin(["clean", "obfuscated_pooled"])]
    summary.to_csv(RESULT_DIR / "robustness_v0.3_summary.csv",
                   index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))
    print("[保存] results/robustness_v0.3.csv, robustness_v0.3_summary.csv")


if __name__ == "__main__":
    main()
