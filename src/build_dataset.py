"""数据集构建脚本（v0.2）

数据来源（全部为公开数据，不自行爬站）：
  恶意样本（按顺序自动降级尝试）：
    1. OpenPhish 公开 feed                      https://openphish.com/feed.txt
    2. Mitchell Krogza Phishing.Database 活跃链接库（GitHub 开源镜像）
    3. Phishing Army 社区钓鱼域名黑名单
  良性样本：Tranco 域名榜单 top-1m            https://tranco-list.eu/top-1m.csv.zip

良性 URL 的路径部分由固定模板 + 固定随机种子生成（见 PATH_TEMPLATES）。
原因：Tranco 只提供裸域名，若良性样本全是 "http://域名/" 这种极短 URL，
模型会直接学到"路径短 = 良性"的捷径，后续加入域名时序特征时就测不出真实增益。
这一步属于样本构造，需在论文"数据集构建"一节如实说明。

用法：
    python src/build_dataset.py --malicious 3000 --benign 3000
    python src/build_dataset.py --malicious-file data/raw/phish.txt --benign-file data/raw/tranco.csv
"""

from __future__ import annotations

import argparse
import csv
import random
import time
import zipfile
from datetime import date
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0"}

# 恶意 URL 数据源：(名称, 下载地址, 本地文件名)
PHISH_SOURCES = [
    ("openphish", "https://openphish.com/feed.txt", "openphish_feed.txt"),
    ("phishing_database",
     "https://ghfast.top/https://raw.githubusercontent.com/mitchellkrogza/"
     "Phishing.Database/master/phishing-links-ACTIVE.txt",
     "phishing_database_active.txt"),
    ("phishing_army", "https://phishing.army/download/phishing_army_blocklist_extended.txt",
     "phishing_army.txt"),
]

TRANCO_URL = "https://tranco-list.eu/top-1m.csv.zip"

# 良性站点的常见路径模板，贴近真实访问结构
PATH_TEMPLATES = [
    "/", "/index.html", "/about", "/about-us", "/contact", "/news",
    "/news/{year}/", "/blog/{word}-{word}/", "/article/{num}.html",
    "/products/{word}", "/product/detail?id={num}", "/category/{word}",
    "/search?q={word}", "/help", "/faq", "/privacy", "/terms",
    "/docs/{word}.html", "/api/v1/{word}", "/user/profile", "/login",
    "/download/{word}.pdf", "/static/img/logo.png", "/en/", "/zh-cn/",
    "/support/ticket/{num}", "/p/{word}", "/list?page={num}",
]

WORDS = [
    "service", "solution", "product", "company", "home", "page", "news",
    "update", "guide", "support", "account", "profile", "order", "detail",
]


def download(url: str, dest: Path, retries: int = 2, timeout: int = 120) -> Path:
    """带重试的下载，已存在则直接复用（保证可复现，避免重复拉取）。"""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[跳过] 已缓存：{dest.name} ({dest.stat().st_size / 1024 / 1024:.1f} MB)")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    for i in range(1, retries + 1):
        try:
            print(f"[下载] {dest.name}  ({url[:70]}...)  第 {i} 次尝试")
            with requests.get(url, headers=UA, timeout=timeout, stream=True) as resp:
                resp.raise_for_status()
                with dest.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        fh.write(chunk)
            print(f"[完成] {dest.name} ({dest.stat().st_size / 1024 / 1024:.1f} MB)")
            return dest
        except Exception as exc:
            print(f"  失败：{type(exc).__name__}: {str(exc)[:100]}")
            if dest.exists():
                dest.unlink()
            if i < retries:
                time.sleep(2 * i)
    raise RuntimeError(f"下载失败：{url}")


def collect_malicious(target: int) -> tuple[list[str], list[str]]:
    """按优先级从多个公开源聚合恶意 URL，凑够 target 条即停。

    返回 (去重后的 URL 列表, 实际使用的源名称列表)。
    """
    merged: dict[str, str] = {}
    used: list[str] = []
    for name, url, fname in PHISH_SOURCES:
        try:
            path = download(url, RAW_DIR / fname)
        except Exception as exc:
            print(f"[跳过源] {name}: {str(exc)[:80]}")
            continue
        got = parse_malicious(path)
        for u in got:
            merged.setdefault(u.strip().lower().rstrip("/"), u)
        used.append(name)
        print(f"[聚合] 当前累计 {len(merged)} 条（源：{name}）")
        if len(merged) >= target:
            break
    if not merged:
        raise RuntimeError("所有恶意样本源均不可用")
    return list(merged.values()), used


def parse_malicious(path: Path) -> list[str]:
    """从文本里抽出 http(s) URL；纯域名行补上 http:// 前缀。"""
    urls: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "//", ";")):
            continue
        if line.startswith(("http://", "https://")):
            urls.append(line.split()[0])
        elif ("." in line) and (" " not in line) and not line.startswith(
                ("ftp://", "ipfs://", "mailto:")):
            urls.append("http://" + line)
    print(f"[恶意样本] 解析出 {len(urls)} 条 URL")
    return urls


def load_benign(path: Path, limit: int, seed: int = 2026) -> list[tuple[str, str]]:
    """从 Tranco 榜单的域名生成良性 URL，返回 [(url, 域名)]。"""
    domains: list[str] = []
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            name = zf.namelist()[0]
            text = zf.read(name).decode("utf-8", errors="ignore")
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")

    for line in text.splitlines():
        parts = line.split(",")
        if len(parts) >= 2:
            domains.append(parts[1].strip())

    domains = [d for d in domains if d and "." in d]
    print(f"[良性样本] 榜单域名 {len(domains)} 个")
    domains = domains[:limit]

    out: list[tuple[str, str]] = []
    for d in domains:
        # 以域名做种子，保证同一域名每次生成的路径一致（可复现）
        rnd = random.Random(f"{seed}-{d}")
        # 主机名形态也要随机化：真实良性流量里 www / m 等子域名很常见，
        # 若良性样本一律是裸域名，模型会把"有子域名"当成恶意信号（捷径）
        host_choice = rnd.random()
        if host_choice < 0.45:
            host_variant = "www." + d          # 主流：约 45% 带 www
        elif host_choice < 0.55:
            host_variant = d                    # 裸域名：约 10%
        else:
            host_variant = rnd.choice(["m.", "blog.", "news.", "en.", "shop.", "support."]) + d

        tpl = rnd.choice(PATH_TEMPLATES)
        path_part = (tpl.replace("{year}", str(rnd.choice([2023, 2024, 2025, 2026])))
                        .replace("{word}", rnd.choice(WORDS))
                        .replace("{num}", str(rnd.randint(1, 9999))))
        scheme = "https" if rnd.random() < 0.95 else "http"
        out.append((f"{scheme}://{host_variant}{path_part}", d))
    return out


def dedupe(urls: list[str]) -> list[str]:
    seen: set[str] = set()
    keep: list[str] = []
    for u in urls:
        key = u.strip().lower().rstrip("/")
        if key and key not in seen:
            seen.add(key)
            keep.append(u.strip())
    return keep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--malicious", type=int, default=3000)
    ap.add_argument("--benign", type=int, default=3000)
    ap.add_argument("--malicious-file", type=str, default="")
    ap.add_argument("--benign-file", type=str, default="")
    ap.add_argument("--seed", type=int, default=42, help="恶意样本抽样种子")
    ap.add_argument("--out", type=str, default=str(DATA_DIR / "dataset.csv"))
    args = ap.parse_args()

    if args.malicious_file:
        mal_all = dedupe(parse_malicious(Path(args.malicious_file)))
        sources = ["local"]
    else:
        mal_all, sources = collect_malicious(args.malicious)

    b_path = Path(args.benign_file) if args.benign_file else download(TRANCO_URL, RAW_DIR / "tranco_top1m.csv.zip")

    rnd = random.Random(args.seed)
    mal = rnd.sample(mal_all, min(args.malicious, len(mal_all)))
    m_source = "+".join(sources)

    ben_pairs = load_benign(b_path, args.benign)
    ben_urls = dedupe([u for u, _ in ben_pairs])
    ben_domain = {u: d for u, d in ben_pairs}

    from features import get_domain  # 复用同一套域名解析逻辑

    rows = []
    for u in mal:
        rows.append({"url": u, "label": 1, "domain": get_domain(u), "source": m_source})
    for u in ben_urls:
        rows.append({"url": u, "label": 0, "domain": ben_domain.get(u) or get_domain(u),
                     "source": "tranco"})

    rows = [r for r in rows if r["domain"]]
    today = date.today().isoformat()
    for r in rows:
        r["collect_date"] = today

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=["url", "label", "domain", "source", "collect_date"])
        writer.writeheader()
        writer.writerows(rows)

    n_mal = sum(r["label"] == 1 for r in rows)
    n_ben = sum(r["label"] == 0 for r in rows)
    uniq_dom = len({r["domain"] for r in rows})
    print(f"\n[输出] {out}")
    print(f"  样本总数 {len(rows)}  |  恶意 {n_mal}  |  良性 {n_ben}  |  唯一域名 {uniq_dom}")
    print(f"  恶意样本来源 {m_source}  |  采集日期 {today}")


if __name__ == "__main__":
    main()
