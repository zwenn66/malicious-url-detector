# 交接说明（HANDOFF）

## 1. 项目是什么

本科毕业设计：《融合域名时序特征与 URL 规范化处理的恶意 URL 检测系统设计与实现》。
离线检测原型：输入 URL 字符串做静态分析，不访问、不解析、不探测目标站点；
WHOIS 仅按唯一域名查询、本地缓存、限速。论文合规边界，任何后续修改都不要突破。

## 2. 当前进度

| 模块 | 状态 |
| --- | --- |
| v0.1 词法/结构特征 + 4 模型基线（XGBoost / LightGBM / RF / LR） | 已完成 |
| v0.2 域名 WHOIS 时序特征 + A/B/C 消融 + 新鲜样本泛化评估 | 已完成（fresh_eval 泄漏已修复代码，待本地重跑更新数字） |
| v0.3 URL 规范化还原 + 混淆测试集鲁棒性评估 | 已完成（见 results/实验记录_v0.3.md） |
| v0.4 SHAP 解释接入界面、风险分层、批量检测完善 | 待做 |

## 3. 关键代码入口

- `src/features.py`：27 维词法/结构特征，FEATURE_NAMES 是固定顺序，改动特征必须同步更新。
- `src/features_temporal.py`：10 维时序特征，缺失用哨兵值 -1，读 `data/whois_cache.jsonl`。
- `src/whois_features.py`：WHOIS 43 端口采集器，缓存追加写、可断点续跑、`--refresh-errors` 重查失败项。
- `src/normalize.py`：v0.3 URL 规范化（离线、有界解码、短链接只标记不展开）。
- `src/ablation.py`：A 仅词法 / B 词法+时序 / C 仅时序；全量 + 可查子集两套指标；5 折 StratifiedGroupKFold。
- `src/fresh_eval.py`：新鲜钓鱼样本泛化评估（已修复泄漏；WHOIS 补查需显式 `--fetch-whois`）。
- `src/robustness.py`：v0.3 混淆鲁棒性评估（8 种标签保持变换，阈值由验证集确定）。
- `src/baseline.py`、`src/build_dataset.py`、`src/plot_results.py`、`src/app.py`（Streamlit 原型，仍为 v0.1 词法模型，v0.4 接入完整链路）。
- `tests/test_normalize.py`：规范化与特征修复的单元测试。
- 实验过程与数字以 `results/实验记录_v0.1.md`、`v0.2.md`、`v0.3.md` 和各 CSV 为准，不要凭记忆改结论。

## 4. 实验口径（改代码/写论文都必须守住）

1. 按域名分组划分，不是随机划分；训练/测试域名重叠必须为 0。
2. 消融必须单独报告"仅 WHOIS 可查子集"指标——恶意域名被封后注册记录消失，
   覆盖率差异本身带类别信息，不能让模型靠缺失指示刷分。
3. 固定随机种子（42），交叉验证报均值 ± 标准差。
4. 主用模型是 XGBoost；多模型加权投票是可降级扩展项，不是必须。
5. 良性样本路径是模板合成（Tranco 只有裸域名），这条局限论文必须如实写，
   不要在代码里"美化"成真实抓取。
6. 低误报工作点（recall@FPR）的阈值必须在验证集上确定，不在评估集上选。

## 5. 已经踩过的坑（别再重复试）

- RDAP 路线不可用：rdap.verisign.com 单请求 12–17 秒或超时，data.icann.org
  连接错误，rdap.org 跟随重定向后超时。现走 WHOIS TCP 43 直连注册局。
- IP 主机不要走 WHOIS：会被 IANA 指向 ARIN 注册库导致超时；采集器里已有 IP
  正则拦截，别去掉。
- .co / .info / .dev / .app / .in 等 TLD 服务器网络不可达，属客观限制，
  续跑也补不全，覆盖率如实报告。
- WHOIS 日期解析：先剥尾部 Z 再按带 Z 的格式匹配会全部失败，
  %Y-%m-%dT%H:%M:%S 等格式已补好。
- 数据源：raw.githubusercontent.com 直连超时，走 shturl.cc/ 代理；
  清华 tuna 镜像在本地不可用，pip 用默认华为云镜像（云端环境相反，以实测为准）。
- streamlit CLI 可能不在 PATH，一律 `python -m streamlit run src/app.py`。
- 已入库 `metrics_A_lexical_only.csv` 的 XGBoost F1 与消融表不一致，
  引用以消融表为准（见实验记录 v0.3 复现说明）。

## 6. 仓库里有什么 / 没有什么

- 已入库：源码、results/ 全部记录与 CSV、outputs/figures、outputs/screenshots、
  data/dataset.csv、data/whois_cache.jsonl。
- 未入库（.gitignore，可由脚本重建）：data/raw/ 原始下载缓存、
  outputs/*.pkl 模型二进制、__pycache__/。
- 复现顺序见 README 第三节。

## 7. 下一步优先做 v0.4

1. 本地重跑修复后的 `fresh_eval.py`，更新 v0.2 新鲜样本数字。
2. SHAP 解释接入 Streamlit；风险分层阈值由验证集确定。
3. app.py 接入"规范化 → 词法+时序 → 模型"完整链路，批量检测完善。
4. 改动后同步更新 README.md 进度表、results/ 实验记录和配图；
   不要只改代码不留实验记录。

## 8. 本地环境备忘（仅作者自己的机器，其他环境不适用）

- Python：`D:\Python311\python.exe`（3.11）；PATH 里残留失效的 `D:\Python314`，别用。
- 依赖清单见 requirements.txt。
- 项目本地路径：`D:\bishe\url-detector`，已关联远程 origin main。
