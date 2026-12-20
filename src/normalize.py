"""URL 规范化还原（v0.3，纯离线静态处理）

目标：把编码混淆、@ 伪装、IP 整数形式、默认端口、点段路径等
"同一资源的不同写法"还原为统一形式，供特征提取使用。

合规边界：本模块不发起任何网络请求，不解析 DNS，不展开短链接。
短链接只做识别并标记 unresolved；若调用方提供本地缓存映射
（shortener_map），才用映射中的目标 URL 继续规范化。

用法：
    from normalize import normalize_url
    r = normalize_url("http://www.google.com@evil.top/%6c%6f%67%69%6e")
    r["normalized"]  # http://evil.top/login
    r["flags"]       # ['userinfo_present', 'percent_decoded_1']
"""

from __future__ import annotations

import html
import ipaddress
import posixpath
import re
from urllib.parse import parse_qsl, quote, unquote, urlsplit, urlunsplit

# 与 features.SHORTENER_HOSTS 保持一致（只识别、不展开）
SHORTENER_HOSTS = {
    "bit.ly", "tinyurl.com", "t.cn", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "rebrand.ly", "cutt.ly", "shorturl.at", "rb.gy", "dwz.cn", "url.cn",
}

MAX_DECODE_LAYERS = 3
_DEFAULT_PORTS = {"http": 80, "https": 443}
_UNICODE_ESCAPE_RE = re.compile(r"\\u([0-9a-fA-F]{4})")
_HEX_IP_RE = re.compile(r"^0x[0-9a-fA-F]+$")
_OCT_IP_RE = re.compile(r"^0[0-7]+$")
_DEC_IP_RE = re.compile(r"^\d+$")


def _bounded_decode(text: str) -> tuple[str, int]:
    """多层百分号解码 + HTML 实体 + \\uXXXX 转义，有界防死循环。

    返回 (解码后文本, 实际解码层数)。
    """
    layers = 0
    cur = text
    for _ in range(MAX_DECODE_LAYERS):
        nxt = unquote(cur)
        nxt = html.unescape(nxt)
        nxt = _UNICODE_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), nxt)
        if nxt == cur:
            break
        layers += 1
        cur = nxt
    return cur, layers


def _parse_int_part(part: str) -> int | None:
    """解析 IP 分段：十进制 / 八进制(0 前缀) / 十六进制(0x 前缀)。"""
    part = part.strip()
    try:
        if _HEX_IP_RE.match(part):
            return int(part, 16)
        if _OCT_IP_RE.match(part) and len(part) > 1:
            return int(part, 8)
        if _DEC_IP_RE.match(part):
            return int(part, 10)
    except ValueError:
        return None
    return None


def normalize_ip_host(host: str) -> tuple[str, str | None]:
    """把各种 IP 写法还原为点分十进制。返回 (host, ip_form 或 None)。"""
    # IPv6
    if ":" in host:
        try:
            return ipaddress.IPv6Address(host).compressed, "ipv6"
        except ValueError:
            return host, None
    # 单整数形式：十进制 / 八进制 / 十六进制（如 2130706433、0x7f000001）
    if _HEX_IP_RE.match(host) or _OCT_IP_RE.match(host) or _DEC_IP_RE.match(host):
        # 纯数字但像普通域名标签时也按整数 IP 处理（浏览器行为一致）
        val = _parse_int_part(host)
        if val is not None and 0 <= val <= 0xFFFFFFFF:
            form = "ip_hex" if _HEX_IP_RE.match(host) else (
                "ip_octal" if _OCT_IP_RE.match(host) and len(host) > 1 else "ip_decimal")
            return str(ipaddress.IPv4Address(val)), form
        return host, None
    # 点分形式（分段可能是八进制/十六进制）
    parts = host.split(".")
    if len(parts) == 4:
        nums = [_parse_int_part(p) for p in parts]
        if all(n is not None and 0 <= n <= 255 for n in nums):
            dotted = ".".join(str(n) for n in nums)
            if dotted != host:
                return dotted, "ip_dotted_alt"
            return dotted, "ipv4"
    return host, None


def _normalize_host(host: str, flags: list[str]) -> str:
    host = (host or "").strip()
    if host != host.lower():
        flags.append("host_case")
    host = host.lower()
    if host.endswith("."):
        flags.append("trailing_dot")
        host = host.rstrip(".")
    # 百分号编码的主机名（如 %65vil.com）
    if "%" in host:
        decoded, layers = _bounded_decode(host)
        if layers:
            flags.append("host_percent_decoded")
            host = decoded.lower().rstrip(".")
    ip_host, ip_form = normalize_ip_host(host)
    if ip_form:
        if ip_form not in ("ipv4", "ipv6"):
            flags.append(ip_form)
        return ip_host
    # Unicode 主机名 -> IDNA/punycode 规范形式
    if any(ord(c) > 127 for c in host):
        try:
            ascii_host = host.encode("idna").decode("ascii")
            flags.append("idna_encoded")
            return ascii_host
        except (UnicodeError, ValueError):
            flags.append("idna_failed")
            return host
    if "xn--" in host:
        flags.append("punycode_host")
    return host


def _normalize_path(path: str, flags: list[str]) -> tuple[str, int]:
    if "\\" in path:
        flags.append("backslash_in_path")
        path = path.replace("\\", "/")
    decoded, layers = _bounded_decode(path)
    if layers:
        flags.append(f"percent_decoded_{layers}")
    path = decoded
    if "//" in path:
        flags.append("duplicate_slashes")
        path = re.sub(r"/{2,}", "/", path)
    if "/./" in path or "/../" in path or path.endswith("/.") or path.endswith("/.."):
        flags.append("dot_segments")
    if path:
        trailing = path.endswith("/")
        norm = posixpath.normpath(path)
        if not norm.startswith("/"):
            norm = "/" + norm
        if trailing and not norm.endswith("/"):
            norm += "/"
        path = norm
    return path or "/", layers


def normalize_url(url: str, shortener_map: dict | None = None) -> dict:
    """规范化单条 URL，返回结构化结果（不发起任何网络请求）。"""
    original = (url or "").strip()
    flags: list[str] = []
    result = {
        "original": original,
        "normalized": original,
        "flags": flags,
        "is_shortener": False,
        "unresolved_shortener": False,
        "decode_layers": 0,
    }
    if not original:
        flags.append("empty")
        return result

    text = original
    if "://" not in text:
        flags.append("missing_scheme")
        text = "http://" + text
    # 反斜杠分隔符混淆 http:\\evil.com\path
    if "\\" in text.split("://", 1)[0] or text.lower().startswith(("http:\\", "https:\\")):
        flags.append("backslash_scheme")
    text = text.replace("\\", "/") if "://" in text.replace("\\", "/") else text

    try:
        parsed = urlsplit(text)
    except ValueError:
        flags.append("invalid_url")
        return result

    scheme = (parsed.scheme or "http").lower()
    if scheme not in _DEFAULT_PORTS:
        flags.append("unsupported_scheme")

    # userinfo 伪装：http://www.google.com@evil.top/ 真实主机是 evil.top
    if parsed.username or parsed.password:
        flags.append("userinfo_present")
        userinfo = parsed.username or ""
        if "." in userinfo:
            flags.append("userinfo_domain_like")

    host = _normalize_host(parsed.hostname or "", flags)

    # 端口：非法端口不抛异常，标记后丢弃；默认端口去除
    port = None
    try:
        port = parsed.port
    except ValueError:
        flags.append("invalid_port")
    if port is not None and _DEFAULT_PORTS.get(scheme) == port:
        flags.append("default_port")
        port = None

    path, layers = _normalize_path(parsed.path or "", flags)
    result["decode_layers"] = layers

    query = parsed.query or ""
    if query:
        decoded_q, q_layers = _bounded_decode(query)
        if q_layers:
            flags.append(f"query_percent_decoded_{q_layers}")
        pairs = parse_qsl(decoded_q, keep_blank_values=True)
        # 去除跟踪参数（utm_*/fbclid/gclid 等）：标准规范化做法，
        # 避免同一资源因营销参数不同而特征漂移；论文中需说明此取舍
        kept = [(k, v) for k, v in pairs
                if not k.lower().startswith("utm_")
                and k.lower() not in ("fbclid", "gclid", "dclid", "msclkid", "ref")]
        if len(kept) != len(pairs):
            flags.append("tracking_params_removed")
            pairs = kept
        if pairs:
            sorted_pairs = sorted(pairs, key=lambda kv: kv[0])
            if sorted_pairs != pairs:
                flags.append("query_sorted")
            query = "&".join(
                f"{quote(k, safe='')}={quote(v, safe='')}" if v else quote(k, safe="")
                for k, v in sorted_pairs
            )
        elif decoded_q and "=" not in decoded_q and "&" not in decoded_q:
            query = decoded_q
        else:
            query = ""

    if parsed.fragment:
        flags.append("fragment_dropped")

    # 短链接：只识别不展开（离线边界）；本地缓存映射可选
    if host in SHORTENER_HOSTS:
        result["is_shortener"] = True
        flags.append("shortener_host")
        if shortener_map and original in shortener_map:
            flags.append("shortener_resolved_from_cache")
            inner = normalize_url(shortener_map[original], shortener_map)
            inner["flags"] = flags + inner["flags"]
            inner["is_shortener"] = True
            inner["original"] = original
            return inner
        result["unresolved_shortener"] = True

    netloc = host
    if ":" in host and not host.startswith("["):  # IPv6
        netloc = f"[{host}]"
    if port is not None:
        netloc = f"{netloc}:{port}"

    result["normalized"] = urlunsplit((scheme, netloc, path, query, ""))
    result["normalized_host"] = host
    return result


if __name__ == "__main__":
    demos = [
        "HTTP://WWW.Google.COM@evil.top:80/%6c%6f%67%69%6e/./a//b#frag",
        "http://2130706433/admin",
        "http://0x7f000001/admin",
        "https://bit.ly/3xYz",
        "http://example.com./login?b=2&a=1",
    ]
    for u in demos:
        r = normalize_url(u)
        print(f"{u}\n  -> {r['normalized']}  flags={r['flags']}")
