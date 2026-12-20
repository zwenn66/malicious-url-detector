"""恶意 URL 检测原型系统（Streamlit 界面，v0.1）

运行：
    streamlit run src/app.py

三个页面：
  1. 单条检测   —— 输入 URL，输出恶意概率、风险等级、特征明细
  2. 批量检测   —— 粘贴或上传 URL 列表，批量出结果并导出 CSV
  3. 实验指标   —— 读取 results/ 下的实验产物，展示模型对比与混淆矩阵
"""

from __future__ import annotations

import io
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from features import FEATURE_NAMES, extract_features, to_vector

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
RESULT_DIR = PROJECT_ROOT / "results"

st.set_page_config(page_title="恶意 URL 检测系统", page_icon="🛡️", layout="wide")

# 风险等级阈值（后续版本中改为由验证集确定，这里先用固定值）
RISK_LEVELS = [(0.9, "高风险"), (0.7, "中风险"), (0.4, "低风险"), (0.0, "安全")]


@st.cache_resource
def load_model() -> tuple[object, str]:
    """优先加载 XGBoost，其次任意可用模型。"""
    candidates = sorted(OUTPUT_DIR.glob("model_*.pkl"),
                        key=lambda p: ("XGBoost" not in p.name, p.name))
    if not candidates:
        raise FileNotFoundError("outputs/ 下没有模型文件，请先运行 python src/baseline.py")
    path = candidates[0]
    return joblib.load(path), path.name


def risk_of(prob: float) -> str:
    for threshold, label in RISK_LEVELS:
        if prob >= threshold:
            return label
    return "安全"


def predict_one(model, url: str) -> tuple[float, dict]:
    feats = extract_features(url)
    prob = float(model.predict_proba([to_vector(feats)])[0][1])
    return prob, feats


# ------------------------------------------------------------------ 侧边栏
st.sidebar.title("🛡️ 恶意 URL 检测")
st.sidebar.caption("融合域名时序特征与 URL 规范化的检测原型  ·  v0.1")

try:
    model, model_name = load_model()
    st.sidebar.success(f"已加载模型：{model_name}")
except FileNotFoundError as exc:
    st.sidebar.error(str(exc))
    model, model_name = None, "未加载"

page = st.sidebar.radio("功能", ["单条检测", "批量检测", "实验指标"])

# ------------------------------------------------------------------ 单条检测
if page == "单条检测":
    st.header("单条 URL 检测")
    url = st.text_input("输入待检测 URL", placeholder="http://example.com/login.php?id=1")
    if st.button("开始检测", type="primary") and url.strip():
        if model is None:
            st.error("模型未加载，请先训练基线模型")
        else:
            prob, feats = predict_one(model, url)
            level = risk_of(prob)
            c1, c2, c3 = st.columns(3)
            c1.metric("恶意概率", f"{prob:.2%}")
            c2.metric("判定结果", "恶意" if prob >= 0.5 else "良性")
            c3.metric("风险等级", level)

            if prob >= 0.7:
                st.error("该 URL 疑似钓鱼 / 欺诈链接，建议不要访问。")
            elif prob >= 0.4:
                st.warning("该 URL 存在可疑特征，访问前请核实域名来源。")
            else:
                st.success("未发现明显恶意特征（模型判定仅供参考）。")

            st.subheader("特征明细")
            df = pd.DataFrame({"特征": list(feats.keys()),
                               "取值": list(feats.values())})
            st.dataframe(df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ 批量检测
elif page == "批量检测":
    st.header("批量 URL 检测")
    st.caption("支持粘贴多行 URL 或上传 .txt / .csv 文件，每行一个 URL")

    text = st.text_area("粘贴 URL 列表", height=180, placeholder="http://a.com\nhttp://b.com")
    uploaded = st.file_uploader("或上传文件", type=["txt", "csv"])

    urls: list[str] = []
    if uploaded is not None:
        content = uploaded.read().decode("utf-8", errors="ignore")
        urls += [ln.strip() for ln in content.splitlines() if ln.strip()]
    if text:
        urls += [ln.strip() for ln in text.splitlines() if ln.strip()]
    urls = list(dict.fromkeys(urls))[:500]  # 去重 + 限流上限

    if urls and st.button("批量检测", type="primary"):
        if model is None:
            st.error("模型未加载，请先训练基线模型")
        else:
            rows = []
            for u in urls:
                prob, _ = predict_one(model, u)
                rows.append({"url": u, "恶意概率": round(prob, 4),
                             "判定": "恶意" if prob >= 0.5 else "良性",
                             "风险等级": risk_of(prob)})
            df = pd.DataFrame(rows)
            st.subheader(f"检测结果（{len(df)} 条，恶意 {int((df['判定']=='恶意').sum())} 条）")
            st.dataframe(df, use_container_width=True, hide_index=True)

            buf = io.BytesIO()
            df.to_csv(buf, index=False, encoding="utf-8-sig")
            st.download_button("导出结果 CSV", buf.getvalue(),
                               file_name="batch_result.csv", mime="text/csv")

# ------------------------------------------------------------------ 实验指标
else:
    st.header("实验指标")
    metric_files = sorted(RESULT_DIR.glob("metrics_*.csv"))
    if not metric_files:
        st.info("results/ 下暂无实验产物，请先运行 python src/baseline.py")
    else:
        for f in metric_files:
            st.subheader(f.stem.replace("metrics_", "实验组："))
            df = pd.read_csv(f, encoding="utf-8-sig")
            st.dataframe(df, use_container_width=True, hide_index=True)
            if "model" in df.columns:
                st.bar_chart(df.set_index("model")[["f1", "roc_auc"]])

    report_files = sorted(RESULT_DIR.glob("report_*.txt"))
    if report_files:
        with st.expander("实验报告全文"):
            st.text(report_files[-1].read_text(encoding="utf-8"))

st.sidebar.divider()
st.sidebar.caption("离线检测原型 · 不对目标站点发起任何主动探测")
