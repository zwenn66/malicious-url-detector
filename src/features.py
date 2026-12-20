"""URL 词法与结构特征提取（v0.1 基线版）

本模块只提取静态特征：不发起任何网络请求，不做 DNS 探测。
域名生命周期时序特征（注册时间 / 过期时间 / 更新时间）在 v0.2 里新增。

用法：
    from features import extract_features, FEATURE_NAMES
    feats = extract_features("http://example.com/login.php?id=1")
"""

from __future__ import annotations

import math
import re
from collections import OrderedDict
from urllib.parse import urlsplit

# ---------------------------------------------------------------- 常量表

# 钓鱼页面高频诱导词。命中越多，风险越高
SUSPICIOUS_WORDS = [
    "login", "signin", "verify", "account", "update", "secure", "security",
    "bank", "paypal", "ebay", "amazon", "apple", "microsoft", "wallet",
    "password", "confirm", "webscr", "billing", "support", "unlock",
    "recover", "suspend", "limited", "alert", "refund", "invoice",
]

# 常见短链接服务域名（只做识别，不展开）
SHORTENER_HOSTS = [
    "bit.ly", "tinyurl.com", "t.cn", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "rebrand.ly", "cutt.ly", "shorturl.at", "rb.gy", "dwz.cn", "url.cn",
]

# 常见顶级域。非常见顶级域（.top/.xyz/.icu 等）在钓鱼样本中出现率偏高
COMMON_TLDS = {
    "com", "org", "net", "edu", "gov", "cn", "uk", "de", "jp", "fr", "ru",
    "us", "ca", "au", "it", "es", "nl", "br", "in", "kr", "tw", "hk",
}

_IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_PUNY_RE = re.compile(r"xn--", re.IGNORECASE)

# tldextract 只用内置快照，suffix_list_urls=() 表示不联网更新，保证离线可用
try:
    import tldextract

    _EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
except Exception:  # pragma: no cover - tldextract 缺失时退化为简单切分
    _EXTRACTOR = None


# ---------------------------------------------------------------- 工具函数

def _entropy(text: str) -> float:
    """字符级香农熵，用来衡量随机串程度（DGA 域名熵通常偏高）。"""
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def split_host(host: str) -> tuple[str, str, str]:
    """拆出 (子域名, 主域名, 顶级域)。"""
    host = (host or "").strip().lower().rstrip(".")
    if not host:
        return "", "", ""
    if _EXTRACTOR is not None:
        try:
            ext = _EXTRACTOR(host)
            return ext.subdomain, ext.domain, ext.suffix
        except Exception:
            pass
    parts = host.split(".")
    if len(parts) >= 2:
        return ".".join(parts[:-2]), parts[-2], parts[-1]
    return "", host, ""


def get_domain(url: str) -> str:
    """取主域名（用于按域名分组划分数据集）。"""
    try:
        host = urlsplit(url if "://" in url else "http://" + url).hostname or ""
    except Exception:
        return ""
    if _IP_RE.match(host):
        return host
    _, domain, suffix = split_host(host)
    return f"{domain}.{suffix}" if domain and suffix else host


# ---------------------------------------------------------------- 主函数

def extract_features(url: str) -> OrderedDict:
    """提取单条 URL 的静态特征，返回有序字典（键顺序即特征顺序）。"""
    url = (url or "").strip()
    try:
        parsed = urlsplit(url if "://" in url else "http://" + url)
    except ValueError:
        parsed = urlsplit("http://invalid.invalid/")
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""
    scheme = (parsed.scheme or "").lower()

    subdomain, domain, suffix = split_host(host)
    full_url_lower = url.lower()

    f = OrderedDict()
    f["url_len"] = len(url)
    f["host_len"] = len(host)
    f["path_len"] = len(path)
    f["query_len"] = len(query)
    f["num_dots_host"] = host.count(".")
    f["num_hyphen_host"] = host.count("-")
    f["num_digit_host"] = sum(c.isdigit() for c in host)
    f["num_subdomain"] = len([p for p in subdomain.split(".") if p]) if subdomain else 0
    f["host_entropy"] = round(_entropy(domain), 4)
    f["url_entropy"] = round(_entropy(url), 4)
    f["has_ip"] = int(bool(_IP_RE.match(host)))
    # has_at 只统计 authority 中的 userinfo 伪装（@ 在主机之前），
    # 路径/查询中的 @（如邮箱参数）不算伪装信号
    authority = url.split("://", 1)[-1].split("/", 1)[0].split("?", 1)[0]
    f["has_at"] = int("@" in authority)
    try:
        f["has_port"] = int(parsed.port is not None)
    except ValueError:  # 非法端口（如 :99999、:abc）不抛异常，记为有端口异常
        f["has_port"] = 1
    f["is_https"] = int(scheme == "https")
    f["num_params"] = len([p for p in query.split("&") if p]) if query else 0
    f["path_depth"] = len([p for p in path.split("/") if p])
    f["num_special_chars"] = sum(full_url_lower.count(c) for c in "?=&%#;")
    f["digit_ratio"] = round(sum(c.isdigit() for c in url) / max(len(url), 1), 4)
    f["upper_ratio"] = round(sum(c.isupper() for c in url) / max(len(url), 1), 4)
    f["num_suspicious_kw"] = sum(w in full_url_lower for w in SUSPICIOUS_WORDS)
    f["has_punycode"] = int(bool(_PUNY_RE.search(host)))
    f["tld_len"] = len(suffix)
    f["tld_is_common"] = int(suffix in COMMON_TLDS)
    f["is_shortener"] = int(host in SHORTENER_HOSTS)
    f["double_slash_in_path"] = int("//" in path)
    f["has_encoded"] = int(("%" in url) or ("\\" in url))
    f["host_is_numeric_tld"] = int(suffix.isdigit()) if suffix else 0
    return f


FEATURE_NAMES: list[str] = list(extract_features("http://example.com/").keys())


def to_vector(feats: dict) -> list[float]:
    """把特征字典转成模型输入向量（顺序与 FEATURE_NAMES 严格一致）。"""
    return [float(feats.get(k, 0.0)) for k in FEATURE_NAMES]


if __name__ == "__main__":
    demo = [
        "https://www.jmu.edu.cn/index.html",
        "http://192.168.10.1/admin/login.php",
        "http://paypal.com.verify-account-secure.top/webscr?cmd=_login",
        "http://bit.ly/3xYz",
    ]
    for u in demo:
        feats = extract_features(u)
        print(f"\n{u}\n  domain={get_domain(u)}")
        for k, v in feats.items():
            print(f"  {k:<24}{v}")
