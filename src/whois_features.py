"""域名生命周期数据采集（WHOIS 协议，v0.2）

设计要点（对应开题里写的边界）：
  1. 只查**唯一域名**，不做逐 URL 查询；
  2. 全量本地缓存，记录查询时间与来源服务器，实验只跑缓存，保证可复现；
  3. 查不到（NXDOMAIN / 服务器不可达 / 无字段）一律标记为缺失，不猜测、不伪造；
  4. 并发受限 + 抖动延迟，避免对注册局服务器造成压力。

输出：data/whois_cache.jsonl，每行一条记录：
  {"domain":..., "status":"ok|not_found|error", "server":..., "creation":...,
   "expiry":..., "updated":..., "query_time":"2026-12-03T22:10:00+08:00"}

用法：
    python src/whois_features.py --limit 30        # 小样本试跑
    python src/whois_features.py --workers 5       # 全量采集（可中断续跑）
"""

from __future__ import annotations

import argparse
import json
import random
import re
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_PATH = DATA_DIR / "whois_cache.jsonl"

# 常用顶级域 → 注册局 WHOIS 服务器（实测可用的地址）
TLD_SERVERS = {
    "com": "whois.verisign.com",
    "net": "whois.verisign.com",
    "org": "whois.publicinterestregistry.org",
    "io": "whois.nic.io",
    "me": "whois.nic.me",
    "club": "whois.nic.club",
    "xyz": "whois.nic.xyz",
    "top": "whois.nic.top",
    "ru": "whois.tcinet.ru",
    "br": "whois.registro.br",
    "cn": "whois.cnnic.cn",
    "uk": "whois.nic.uk",
    "jp": "whois.jprs.jp",
    "fr": "whois.nic.fr",
    "de": "whois.denic.de",
    "info": "whois.nic.info",
    "co": "whois.nic.co",
    "dev": "whois.nic.google",
    "app": "whois.nic.google",
    "live": "whois.nic.live",
    "in": "whois.nixiregistry.in",
    "it": "whois.nic.it",
    "es": "whois.nic.es",
    "nl": "whois.domain-registry.nl",
    "au": "whois.auda.org.au",
    "ca": "whois.cira.ca",
    "kr": "whois.kr",
    "tw": "whois.twnic.net.tw",
    "hk": "whois.hkirc.hk",
    "sg": "whois.sgnic.sg",
}

# 日期字段关键词 → 归一化字段名
FIELD_PATTERNS = {
    "creation": [r"creation date", r"created", r"regist(?:ered|ration) (?:date|time)",
                 r"registration time", r"registered date", r"created on", r"domain registration date"],
    "expiry": [r"registry expiry date", r"registrar registration expiration date",
               r"expiration date", r"expiration time", r"expiry date", r"expires",
               r"paid-till", r"expire date", r"renewal date"],
    "updated": [r"updated date", r"last updated", r"last modified", r"last changed",
                r"updated", r"modified date", r"changed"],
}

DATE_FORMATS = [
    "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d", "%Y/%m/%d", "%Y%m%d", "%d-%b-%Y", "%d.%m.%Y", "%Y.%m.%d",
    "%d/%m/%Y",
]

_print_lock = threading.Lock()
_cache_lock = threading.Lock()
_server_lock = threading.Lock()
_server_memo: dict[str, str | None] = {}

# IP 地址注册库：说明这个"域名"其实是 IP，直接判为不可查
IP_REGISTRY_MARKERS = ("arin.net", "ripe.net", "apnic.net", "lacnic.net", "afrinic.net")
_IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def parse_date(raw: str) -> datetime | None:
    """把各注册局五花八门的日期格式统一成 datetime(UTC)。"""
    if not raw:
        return None
    s = raw.strip().strip(".").strip()
    # 去掉时区偏移（+08:00 / -05:00），统一按 UTC 近似
    s = re.sub(r"[+-]\d{2}:\d{2}$", "", s).strip()
    s = s.replace("Z", "").strip()
    for fmt in DATE_FORMATS:
        try:
            dt = datetime.strptime(s, fmt)
            return dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def whois_query(server: str, question: str, timeout: int = 8, retries: int = 1) -> str:
    """裸 socket 查询 WHOIS 43 端口，返回原始文本。"""
    last_err = None
    for attempt in range(retries + 1):
        try:
            with socket.create_connection((server, 43), timeout=timeout) as s:
                s.sendall((question + "\r\n").encode())
                chunks = []
                total = 0
                while True:
                    data = s.recv(8192)
                    if not data:
                        break
                    chunks.append(data)
                    total += len(data)
                    if total > 300000:
                        break
            return b"".join(chunks).decode("utf-8", "ignore")
        except Exception as exc:  # 超时、DNS 失败、连接重置
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"{type(last_err).__name__}: {last_err}")


def resolve_server(tld: str) -> str | None:
    """先查内置映射，再向 IANA 询问该顶级域的 WHOIS 服务器（结果按 TLD 缓存）。"""
    if not tld or tld.isdigit() or len(tld) > 12:
        return None  # 纯数字/超长"顶级域"，基本是 IP 或脏数据
    with _server_lock:
        if tld in _server_memo:
            return _server_memo[tld]
    server: str | None = None
    if tld in TLD_SERVERS:
        server = TLD_SERVERS[tld]
    else:
        try:
            txt = whois_query("whois.iana.org", tld, timeout=5, retries=0)
            for line in txt.splitlines():
                low = line.lower()
                if low.startswith(("whois:", "refer:")):
                    cand = line.split(":", 1)[1].strip()
                    if any(m in cand for m in IP_REGISTRY_MARKERS):
                        cand = None
                    server = cand
                    break
        except Exception:
            server = None
    with _server_lock:
        _server_memo[tld] = server
    return server


def parse_whois_text(text: str) -> dict:
    """从原始 WHOIS 文本里抽取注册 / 到期 / 更新日期。"""
    result: dict[str, datetime | None] = {"creation": None, "expiry": None, "updated": None}
    if not text:
        return result
    for line in text.splitlines():
        if ":" not in line:
            continue
        key_part, value_part = line.split(":", 1)
        key = key_part.strip().lower()
        value = value_part.strip()
        if not value:
            continue
        for field, patterns in FIELD_PATTERNS.items():
            if result[field] is not None:
                continue
            if any(re.search(p, key) for p in patterns):
                dt = parse_date(value)
                if dt:
                    result[field] = dt
                    break
    return result


def load_cache() -> dict[str, dict]:
    """读已缓存的记录，用于断点续跑。"""
    cache: dict[str, dict] = {}
    if CACHE_PATH.exists():
        with CACHE_PATH.open("r", encoding="utf-8") as fh:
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


def append_cache(rec: dict) -> None:
    with _cache_lock:
        with CACHE_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def fetch_one(domain: str) -> dict:
    """查询单个域名，返回缓存记录。"""
    tld = domain.rsplit(".", 1)[-1].lower()
    rec = {
        "domain": domain,
        "status": "error",
        "server": None,
        "creation": None,
        "expiry": None,
        "updated": None,
        "query_time": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    if _IP_RE.match(domain):
        # IP 没有注册时间概念，直接记为不可查
        rec["status"] = "ip_host"
        return rec
    server = resolve_server(tld)
    if not server:
        rec["status"] = "no_server"
        return rec
    rec["server"] = server
    try:
        text = whois_query(server, domain)
    except Exception as exc:
        rec["status"] = "error"
        rec["error"] = str(exc)[:80]
        return rec

    low = text.lower()
    if any(k in low for k in ["no matching record", "not found", "no match for",
                              "no entries found", "domain not found", "no data found",
                              "status: available", "no such domain", "does not exist",
                              "not registered"]):
        rec["status"] = "not_found"
        return rec

    dates = parse_whois_text(text)
    for k, v in dates.items():
        rec[k] = v.isoformat() if v else None
    rec["status"] = "ok" if any(dates.values()) else "no_field"
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default=str(DATA_DIR / "dataset.csv"))
    ap.add_argument("--limit", type=int, default=0, help="只查前 N 个域名（0 表示全量）")
    ap.add_argument("--workers", type=int, default=5, help="并发线程数，建议 ≤6")
    ap.add_argument("--refresh-errors", action="store_true",
                    help="重查历史上 status 为 error / no_field 的域名（解析逻辑修正后用）")
    args = ap.parse_args()

    df = pd.read_csv(args.data, encoding="utf-8-sig")
    domains = sorted(df["domain"].dropna().unique().tolist())
    print(f"[域名] 数据集中唯一域名 {len(domains)} 个")

    cache = load_cache()
    print(f"[缓存] 已有记录 {len(cache)} 条")

    todo = []
    for d in domains:
        rec = cache.get(d)
        if rec is None or (args.refresh_errors and rec.get("status") in ("error", "no_field")):
            todo.append(d)
    if args.limit:
        todo = todo[:args.limit]
    print(f"[待查] {len(todo)} 个，并发 {args.workers}")

    if not todo:
        print("[完成] 无需查询")
        return

    done = 0
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_one, d): d for d in todo}
        for fut in as_completed(futures):
            domain = futures[fut]
            try:
                rec = fut.result()
            except Exception as exc:
                rec = {"domain": domain, "status": "error", "server": None,
                       "creation": None, "expiry": None, "updated": None,
                       "query_time": datetime.now().astimezone().isoformat(timespec="seconds"),
                       "error": f"{type(exc).__name__}"}
            append_cache(rec)
            cache[domain] = rec
            done += 1
            if done % 100 == 0 or done == len(todo):
                elapsed = time.time() - t_start
                rate = done / max(elapsed, 1e-6)
                eta = (len(todo) - done) / max(rate, 1e-6)
                ok = sum(1 for r in cache.values() if r.get("status") == "ok")
                with _print_lock:
                    print(f"  进度 {done}/{len(todo)}  成功 {ok}/{len(cache)}  "
                          f"{rate:.1f} 域名/秒  预计剩余 {eta/60:.1f} 分钟")
            # 轻微抖动，降低对注册局的压力
            time.sleep(random.uniform(0.05, 0.2))

    stats: dict[str, int] = {}
    for r in cache.values():
        stats[r.get("status", "?")] = stats.get(r.get("status", "?"), 0) + 1
    total = len(domains)
    covered = sum(1 for d in domains if cache.get(d, {}).get("creation"))
    print(f"\n[状态分布] {stats}")
    print(f"[覆盖率] {covered}/{total} 个域名有注册时间，缺失率 {(1 - covered / total):.2%}")

    # 分类别覆盖率：恶意域名常因被封禁/下架而查不到，这个差异必须在论文里报告
    label_map = dict(zip(df["domain"], df["label"]))
    for label, name in ((1, "恶意"), (0, "良性")):
        ds = [d for d in domains if label_map.get(d) == label]
        if not ds:
            continue
        c = sum(1 for d in ds if cache.get(d, {}).get("creation"))
        print(f"  {name}域名 {len(ds)} 个，可查到注册时间 {c} 个，覆盖率 {c / len(ds):.2%}")
    print(f"[输出] {CACHE_PATH}")


if __name__ == "__main__":
    main()
