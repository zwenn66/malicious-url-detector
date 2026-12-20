"""域名生命周期时序特征派生（v0.2）

从 whois_cache.jsonl 里读出注册 / 到期 / 更新时间，以**样本采集时间**为基准
计算出域名年龄、剩余有效期、最近更新时间等特征。

缺失处理原则：
  - 查不到的域名，`has_whois = 0`，其余数值特征统一置为 -1（缺失哨兵值）；
  - 树模型可以直接处理哨兵值，论文里需说明"缺失指示 + 哨兵值"这一处理方式；
  - 缺失率必须在实验章节报告，不能隐去。
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_PATH = DATA_DIR / "whois_cache.jsonl"

# 缺失哨兵值：树模型可以把 -1 当作一个独立的取值分支
MISSING = -1.0

TEMPORAL_FEATURES = [
    "has_whois",        # 是否查到注册数据（缺失指示）
    "age_days",         # 域名年龄 = 采集日 - 注册日
    "age_log",          # log1p(age)，压缩长尾
    "is_new_90",        # 注册不足 90 天（钓鱼域名典型特征）
    "is_young_365",     # 注册不足一年
    "days_to_expiry",   # 距到期天数（负值表示已过期）
    "expiry_lt_180",    # 剩余有效期不足 180 天
    "days_since_update",  # 距最近一次更新时间
    "update_recent_30",   # 30 天内有过更新
    "reg_span_days",    # 注册到到期的时间跨度
]

DATE_FIELDS = ("creation", "expiry", "updated")


def _parse_dt(value) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value))
    except Exception:
        return None


def load_whois(path: Path = CACHE_PATH) -> dict[str, dict]:
    """读取 WHOIS 缓存，返回 {域名: 记录}。"""
    cache: dict[str, dict] = {}
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                cache[rec["domain"]] = rec
            except Exception:
                continue
    return cache


def empty_features() -> dict:
    out = {"has_whois": 0}
    for name in TEMPORAL_FEATURES[1:]:
        out[name] = MISSING
    return out


def compute(rec: dict | None, ref: datetime) -> dict:
    """单个域名的时序特征。ref 为样本采集时间。"""
    if not rec:
        return empty_features()
    creation = _parse_dt(rec.get("creation"))
    if creation is None:
        return empty_features()

    if creation.tzinfo is None:
        creation = creation.replace(tzinfo=timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)

    age = (ref - creation).days
    out = {
        "has_whois": 1,
        "age_days": float(max(age, 0)),
        "age_log": round(math.log1p(max(age, 0)), 4),
        "is_new_90": int(age < 90),
        "is_young_365": int(age < 365),
    }

    expiry = _parse_dt(rec.get("expiry"))
    if expiry is not None:
        exp = expiry if expiry.tzinfo else expiry.replace(tzinfo=timezone.utc)
        days_left = (exp - ref).days
        out["days_to_expiry"] = float(days_left)
        out["expiry_lt_180"] = int(days_left < 180)
        out["reg_span_days"] = float((exp - creation).days)
    else:
        out["days_to_expiry"] = MISSING
        out["expiry_lt_180"] = MISSING
        out["reg_span_days"] = MISSING

    updated = _parse_dt(rec.get("updated"))
    if updated is not None:
        upd = updated if updated.tzinfo else updated.replace(tzinfo=timezone.utc)
        days_since = (ref - upd).days
        out["days_since_update"] = float(max(days_since, 0))
        out["update_recent_30"] = int(0 <= days_since <= 30)
    else:
        out["days_since_update"] = MISSING
        out["update_recent_30"] = MISSING

    return out


def build_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """为数据集逐行派生出时序特征表（按域名查缓存，同一域名复用）。"""
    cache = load_whois()
    ref_dates = pd.to_datetime(df["collect_date"], errors="coerce")
    ref_default = datetime.now(timezone.utc)

    rows = []
    # memo 键必须含采集日期：同一域名在不同采集日的年龄特征不同
    memo: dict[tuple, dict] = {}
    for domain, ref in zip(df["domain"], ref_dates):
        ref_dt = ref.to_pydatetime() if pd.notna(ref) else ref_default
        key = (domain, ref_dt.date().isoformat())
        if key not in memo:
            memo[key] = compute(cache.get(domain), ref_dt)
        rows.append(memo[key])
    return pd.DataFrame(rows, columns=TEMPORAL_FEATURES, index=df.index)


if __name__ == "__main__":
    df = pd.read_csv(DATA_DIR / "dataset.csv", encoding="utf-8-sig")
    feats = build_matrix(df)
    joined = pd.concat([df[["url", "label", "domain"]], feats], axis=1)
    print(f"样本 {len(joined)}，唯一域名 {df['domain'].nunique()}")
    print(f"WHOIS 覆盖：{feats['has_whois'].mean():.2%}")
    print("\n各分类覆盖率：")
    print(joined.groupby("label")["has_whois"].agg(["mean", "count"]).to_string())
    print("\n年龄分组（仅覆盖到的样本）：")
    sub = joined[joined["has_whois"] == 1]
    print(pd.cut(sub["age_days"], [-1, 30, 90, 180, 365, 1000, 10000])
          .value_counts().sort_index().to_string())
