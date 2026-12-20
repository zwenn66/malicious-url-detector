# 融合域名时序特征与 URL 规范化处理的恶意 URL 检测系统

本科毕业设计项目 · 网络空间安全专业

## 一、项目定位

在传统 URL 词法 / 结构特征基础上，引入**域名生命周期时序特征**（注册、过期、更新时间），
并通过 **URL 规范化还原** 提升对编码混淆、伪装跳转、短链接等绕过手段的鲁棒性，
最终交付一个基于 Streamlit 的可视化检测原型系统。

| 模块 | 论文对应 | 状态 |
| --- | --- | --- |
| 词法 / 结构特征 + 基线模型（4 模型对比） | 对照组（消融实验 A 组） | v0.1 已完成 |
| 域名时序特征 + 消融实验 + 新鲜样本泛化评估 | 创新点 1 | v0.2 已完成 |
| URL 规范化还原 + 混淆样本鲁棒性评估 | 创新点 2 | v0.3 已完成 |
| SHAP 可解释 + 风险分层 + Streamlit 系统完善 | 创新点 3 | v0.4 待做 |

## 二、目录结构

```
url-detector/
├─ data/
│  ├─ raw/                 # OpenPhish feed、Tranco 榜单原始文件（脚本自动下载缓存，不入库）
│  ├─ dataset.csv          # 标注数据集：url / label / domain / source / collect_date（已入库）
│  └─ whois_cache.jsonl    # WHOIS 查询缓存（JSONL，可断点续跑，已入库）
├─ src/
│  ├─ normalize.py          # URL 规范化还原（离线，v0.3）
│  ├─ robustness.py         # 混淆鲁棒性评估（v0.3）
│  ├─ features.py          # 27 维词法 / 结构特征提取
│  ├─ build_dataset.py     # 数据集构建（多源恶意样本聚合 + Tranco 良性采样）
│  ├─ baseline.py          # 基线训练评估（GroupShuffleSplit + 5 折按域名分组交叉验证）
│  ├─ whois_features.py    # WHOIS 43 端口采集器（多线程、缓存、缺失标记、断点续跑）
│  ├─ features_temporal.py  # 10 维域名时序特征派生（年龄 / 有效期 / 更新间隔 / 缺失指示）
│  ├─ ablation.py          # A/B/C 三组消融 + 交叉验证 + 增益对比
│  ├─ fresh_eval.py        # 当日新鲜钓鱼样本泛化评估
│  ├─ plot_results.py      # 论文配图（指标对比 / ROC / 特征重要性）
│  └─ app.py               # Streamlit 检测原型（单条 / 批量 / 实验指标）
├─ results/                # 指标 CSV、实验记录 md、评估报告 txt
├─ outputs/
│  ├─ *.pkl                # 模型二进制（不入库，由训练脚本重建）
│  ├─ figures/             # 论文配图
│  ├─ screenshots/          # 界面演示截图
│  ├─ feature_names.json    # 特征名固定顺序
│  └─ ablation_meta.json   # 消融实验元信息
├─ requirements.txt
└─ README.md
```

> 入库内容：源码、`results/` 实验产物、`outputs/figures` 与 `outputs/screenshots` 图片、
> `data/dataset.csv`、`data/whois_cache.jsonl`。
> 不入库：`data/raw/` 原始下载缓存（`build_dataset.py` 可重新下载）、`outputs/*.pkl` 模型文件（训练脚本可重建）。

## 三、环境与复现

Python 3.11+，建议先建虚拟环境。

```powershell
# 1. 安装依赖
python -m pip install -r requirements.txt

# 2. 构建数据集（恶意 / 良性各 5000 条；已有 data/dataset.csv 可跳过）
python src/build_dataset.py --malicious 5000 --benign 5000

# 3. 采集 WHOIS 域名时序数据（已有 whois_cache.jsonl 可跳过；缓存自动跳过已查域名）
python src/whois_features.py --workers 6

# 4. 基线模型训练与评估（--cv 额外跑 5 折按域名分组交叉验证）
python src/baseline.py --cv

# 5. A/B/C 三组消融实验
python src/ablation.py

# 6. 新鲜钓鱼样本泛化评估
python src/fresh_eval.py

# 7. 生成论文配图
python src/plot_results.py

# 8. 混淆鲁棒性评估（v0.3，离线）
python src/robustness.py

# 9. 启动 Streamlit 原型
python -m streamlit run src/app.py
```

> 若终端里 `streamlit` 命令不在 PATH，统一用 `python -m streamlit` 调用；
> 若 `python` 指向错误解释器，改用对应解释器的完整路径。

## 四、已完成的实验结论（摘要）

详细数据见 `results/`，过程记录见 `results/实验记录_v0.1.md`、`results/实验记录_v0.2.md`、`results/实验记录_v0.3.md`。

- **划分方式**：按主域名分组划分（`GroupShuffleSplit(groups=domain)`），训练 / 测试集域名重叠为 0，
  避免同一域名的 URL 同时出现在两侧导致指标虚高。
- **v0.1 基线**：XGBoost 在按域名分组划分上 AUC 0.9938，为当前主用模型；
  对比 LightGBM、RandomForest、LogisticRegression。
- **v0.2 消融**：A 仅词法（27 维）/ B 词法+时序（37 维）/ C 仅时序（10 维）。
  词法特征已接近天花板（AUC ≈ 0.994），全量平均指标增益有限（F1 +0.001~+0.009，AUC +0.001~+0.007）；
  仅时序特征单用 AUC 0.7062 / PR-AUC 0.6024，本身具备判别力但与词法信息高度重叠。
- **新鲜样本泛化**：在 OpenPhish 当日 300 条钓鱼 + 300 条良性的分布外评估集上，
  随机森林在 FPR=1% 工作点召回率 0.9167 → 0.9733（+5.66 个百分点），AUC 0.9950 → 0.9987。
  时序特征的价值集中体现在**低误报工作点 + 未见过的新样本**这一真实部署场景。

## 五、方法上的关键设计（写论文时要用到）

1. **按域名分组划分，不做随机划分。** 钓鱼样本中同一域名常带大量不同 URL，随机划分会让
   模型靠"记住域名"刷分；本项目按主域名分组，并核对训练 / 测试域名重叠数为 0。

2. **良性样本路径为模板生成，需在论文中如实说明。** Tranco 只提供裸域名，若良性 URL 全是
   极短裸域名，模型会学到"路径短 = 良性"的捷径。良性主机名与路径由固定模板 + 以域名为种子的
   随机数生成（同域名结果可复现）。局限：路径并非真实抓取，与真实良性流量分布仍有差距，
   属数据局限，在"研究局限"一节说明。

3. **不爬站、不探测。** 恶意样本取 OpenPhish 公开 feed / 公开活跃链接库 / 域名黑名单，
   良性样本取 Tranco 公开榜单；全程不对目标站点发起请求。WHOIS 仅按唯一域名查询、本地缓存、限速。

4. **指标可复现。** 固定随机种子，交叉验证报均值与标准差；`results/cv_*.csv` 是论文表格的直接来源。

## 六、已知局限（论文需如实报告）

- WHOIS 样本级覆盖率 54.28%（恶意 35.66% / 良性 72.90%），缺失率与分类别覆盖率须在论文中报告；
  消融单独给出"仅 WHOIS 可查子集"指标，避免模型靠缺失指示刷分。
- 累积链接库中的恶意域名年龄偏老（中位约 11.6 年，90 天内新注册仅 2.7%），削弱了
  "新注册域名"这一信号；后续可引入当日新注册域名样例做专项验证。
- 尚未做按采集时间的跨时间切分实验（当前数据集采集日只有一天）。
- 时序特征暂只用到注册 / 到期 / 更新三类时间，DNS 解析时序、注册商变更等尚未纳入。

## 七、合规边界

系统为离线检测原型，仅对用户输入的 URL 字符串做静态分析，不访问、不解析、不探测目标站点；
WHOIS / RDAP 查询仅针对唯一域名且结果本地缓存、查询限速。

- **v0.3 规范化与鲁棒性**：8 种标签保持混淆变换下，raw 词法组 F1
  0.9685→0.7941、固定阈值实际 FPR 1.8%→46.3%；规范化后指标与干净集一致
  （变换被逐一逆转），normalized+时序组混淆 AUC 0.9935、实际 FPR 0.95%。
  规范化在干净集有小幅代价（F1 0.9572 vs raw 0.9685），双通道干净集最高
  但混淆误报仍高。详见 `results/实验记录_v0.3.md`。
