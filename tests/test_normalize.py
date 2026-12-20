"""v0.3 规范化与小 bug 修复的单元测试（纯离线）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from features import FEATURE_NAMES, extract_features
from normalize import normalize_url


def test_feature_names_unchanged():
    assert len(FEATURE_NAMES) == 27
    assert FEATURE_NAMES[0] == "url_len"


def test_invalid_port_no_crash():
    f = extract_features("http://example.com:99999/login")
    assert f["has_port"] == 1


def test_has_at_only_authority():
    assert extract_features("http://example.com/p?email=a@b.com")["has_at"] == 0
    assert extract_features("http://google.com@evil.top/")["has_at"] == 1


def test_userinfo_deception():
    r = normalize_url("http://www.google.com@evil.top/login")
    assert r["normalized"] == "http://evil.top/login"
    assert "userinfo_domain_like" in r["flags"]


def test_percent_decode_bounded():
    r = normalize_url("http://evil.top/%256c%256f%2567%2569%256e")
    assert r["normalized"] == "http://evil.top/login"
    assert r["decode_layers"] == 2
    # 深层嵌套编码必须有界终止
    deep = "http://evil.top/" + "%" + "25" * 20 + "6c"
    r2 = normalize_url(deep)
    assert r2["decode_layers"] <= 3


def test_ip_forms():
    assert normalize_url("http://2130706433/a")["normalized"] == "http://127.0.0.1/a"
    assert normalize_url("http://0x7f000001/a")["normalized"] == "http://127.0.0.1/a"
    assert normalize_url("http://0177.0.0.1/a")["normalized"] == "http://127.0.0.1/a"


def test_default_port_trailing_dot_fragment():
    r = normalize_url("https://Example.COM.:443/login#frag")
    assert r["normalized"] == "https://example.com/login"
    assert "default_port" in r["flags"] and "fragment_dropped" in r["flags"]


def test_dot_segments_and_slashes():
    r = normalize_url("http://example.com/a/./b/../c//d")
    assert r["normalized"] == "http://example.com/a/c/d"


def test_idna():
    r = normalize_url("https://münchen.de/")
    assert r["normalized"] == "https://xn--mnchen-3ya.de/"


def test_shortener_unresolved_offline():
    r = normalize_url("https://bit.ly/3xYz")
    assert r["is_shortener"] and r["unresolved_shortener"]
    r2 = normalize_url("https://bit.ly/3xYz",
                       shortener_map={"https://bit.ly/3xYz": "http://evil.top/login"})
    assert r2["normalized"] == "http://evil.top/login"
    assert not r2["unresolved_shortener"]


def test_query_sorted_and_decoded():
    r = normalize_url("http://example.com/?b=%6c%6f%67%69%6e&a=1")
    assert r["normalized"] == "http://example.com/?a=1&b=login"


def test_tracking_params_removed():
    r = normalize_url("http://example.com/p?utm_source=mail&a=1")
    assert r["normalized"] == "http://example.com/p?a=1"
    assert "tracking_params_removed" in r["flags"]
