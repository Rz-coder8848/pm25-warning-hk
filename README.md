# 香港 PM2.5 次日超标预警

基于多源观测与再分析数据的机器学习项目。以香港环境保护署（EPD）18 个空气质量监测站的真实日观测为标签，融合 CAMS 大气成分再分析、ERA5 气象再分析与 NASA POWER / MERRA-2 气象与气溶胶数据，预测次日站点日均 PM2.5 是否超过 25 μg/m³。

- 开题报告：[`report/开题报告.html`](report/开题报告.html)
- 数据规模：46,639 个站点-日，2019-01-01 至 2026-05-31
- 任务：二分类（次日 PM2.5 > 25 μg/m³），正例率约 15.1%
- 最佳模型（验证集 PR-AUC 选择）：随机森林
- 测试集：ROC-AUC 0.905，PR-AUC 0.610，F1 0.608（F1 最优阈值）
- 召回优先阈值：Recall 0.738，Precision 0.510

## 1. 项目结构

```
pm25-warning-hk/
├── collect/
│   ├── collect_epd.py            # 香港 EPD 表单下载 + 清洗
│   ├── collect_openmeteo.py      # CAMS 空气质量 + ERA5 气象
│   └── collect_nasa_power.py     # NASA POWER / MERRA-2
├── src/
│   ├── build_dataset.py          # 站点-日面板、目标、切分、数据审计
│   ├── features.py               # 滞后/滑动/气象/气溶胶/日历/站点特征
│   ├── train.py                  # 基线、LR、RF、ET、GBDT、阈值、消融
│   ├── make_figures.py           # 报告图表
│   ├── predict.py                # 预测 CLI
│   └── build_report.py           # 将图表内嵌到 HTML 报告
├── data/
│   ├── raw/                      # 原始 CSV/JSON 与采集日志
│   └── processed/                # 面板、特征矩阵、审计、最新预警
├── models/                       # 模型、指标、预测、特征重要性
├── figures/                      # 图表 PNG
├── report/
│   ├── report_template.html      # 报告模板（图片占位符）
│   └── 开题报告.html              # 最终自包含报告
├── requirements.txt
└── README.md
```

## 2. 数据来源

| 来源 | 入口 | 采集方式 | 范围 | 用途 |
|---|---|---|---|---|
| 香港 EPD 空气质量监测网络 | [EPICDI](https://cd.epic.epd.gov.hk/EPICDI/air/station/?lang=en) | GET 页面 + POST JSF 表单下载 CSV | 18 站，2019-01-01–2026-05-31，日尺度 | 目标标签 + 污染物滞后特征 |
| CAMS（Open-Meteo） | [Air Quality API](https://open-meteo.com/en/docs/air-quality-api) | REST GET，无需密钥 | 香港点位，小时尺度；有效覆盖 2022-08 起 | 独立污染场交叉核验 |
| ERA5（Open-Meteo） | [Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) | REST GET | 香港点位，小时尺度，全时段 | 气象驱动特征 |
| NASA POWER / MERRA-2 | [Daily Point API](https://power.larc.nasa.gov/docs/services/api/) | REST GET | 香港点位，日尺度，全时段 | 独立气象 + AOD 气溶胶特征 |

所有主数据均由 `collect/` 下脚本程序化采集；原始响应、整理后 CSV 与采集日志保存在 `data/raw/`。

## 3. 环境与运行

建议使用 Python 3.7（与开发环境一致）：

```bash
pip install -r requirements.txt

# 采集数据
python collect/collect_epd.py
python collect/collect_openmeteo.py
python collect/collect_nasa_power.py

# 构建数据集与特征
python src/build_dataset.py
python src/features.py

# 训练、评估、消融
python src/train.py

# 生成图表
python src/make_figures.py

# 生成自包含 HTML 报告
python src/build_report.py --repo-url "https://gitee.com/your-account/pm25-warning-hk"

# 预测示例
python src/predict.py --station "CAUSEWAY BAY" --date 2026-05-30
python src/predict.py --latest
```

说明：`data/processed/model_dataset.csv` 体积较大，默认不纳入 Git（见 `.gitignore`）；运行 `src/build_dataset.py` 可重新生成。`features.csv.gz` 与压缩后的模型文件已保留，便于快速复核。

## 4. 方法概要

### 4.1 目标定义

对站点 `s`、日期 `t`：

- `target = 1` 当且仅当次日（`t+1`）站点日均 PM2.5 `> 25 μg/m³`。
- 25 μg/m³ 对应 WHO 2005 年 24 小时准则值；本数据正例率约 15.1%。

### 4.2 时间切分

| 切分 | 时间范围 | 行数 | 正例率 |
|---|---|---|---|
| train | 2019-01-01–2023-12-31 | 31,105 | 15.6% |
| val | 2024-01-01–2024-12-31 | 6,450 | 14.6% |
| test | 2025-01-01–2026-05-31 | 9,084 | 14.1% |

严格按时间切分，不随机打乱；测试集只用于最终评估。

### 4.3 特征（139 维）

- EPD 观测与滞后（49）：PM2.5/PM10/NO₂/O₃/CO 的 1/2/3/7 日滞后、3/7 日滑动均值、7 日标准差、3 日最大值、差分；NOₓ/SO₂ 当日值；缺失指示器。
- ERA5 气象（40）：气温、湿度、露点、气压、风速、边界层高度、降水的当日/滞后/滑动值；风向 sin/cos、云量、辐射、阵风。
- NASA POWER 与双源差异（25）：气温、最高/最低温、湿度、风速、降水、气压、AOD_55、风向 sin/cos；ERA5−NASA 差异。
- 日历（6）：月份、星期、周末、季度、年积日 sin/cos。
- 站点（19）：18 个站点 one-hot + 路边站标记。

所有滞后/滑动特征只使用 `t` 日及以前的数据；缺失填补参数只在训练集上估计。

### 4.4 模型与评估

- 基线：持续性（今天超标→明天超标）。
- 模型：逻辑回归、随机森林、ExtraTrees、梯度提升。
- 选择：验证集 PR-AUC；阈值分别在验证集上按 F1 最优、召回率 ≥ 0.75 选择。
- 指标：ROC-AUC、PR-AUC、Brier、Accuracy、Precision、Recall、F1、混淆矩阵。
- 消融：仅 EPD → +ERA5 → +NASA POWER。

## 5. 主要结果

| 模型 | 验证 PR-AUC | 测试 PR-AUC | 测试 ROC-AUC | 测试 F1 |
|---|---|---|---|---|
| 持续性基线 | 0.4377 | 0.4018 | 0.7588 | 0.5859 |
| 逻辑回归 | 0.7081 | **0.6297** | 0.9028 | 0.6062 |
| **随机森林** | **0.7115** | 0.6103 | **0.9050** | **0.6077** |
| ExtraTrees | 0.7036 | 0.6124 | 0.9031 | 0.5955 |
| 梯度提升 | 0.6900 | 0.5834 | 0.9000 | 0.5923 |

随机森林测试集详细指标（F1 阈值 0.514）：Accuracy 0.881、Precision 0.570、Recall 0.650、F1 0.608、ROC-AUC 0.905、PR-AUC 0.610、Brier 0.089。

召回优先阈值 0.435：Recall 0.738、Precision 0.510、F1 0.603。

数据源消融（测试集 PR-AUC）：仅 EPD 0.6012 → +ERA5 0.6030 → +NASA POWER 0.6069。外生特征带来小幅但方向一致的增益；EPD 的滞后污染物特征仍是主要信号。

## 6. 复现与校验

- 随机种子：42。
- 数据审计：`data/processed/data_audit.json`（行数、切分、正例率、缺失率、CAMS/EPD 与 ERA5/NASA 一致性）。
- 模型指标：`models/metrics.json`、`models/model_comparison.csv`、`models/ablation.csv`。
- 预测结果：`models/predictions_test_best.csv`、`models/predictions_val_best.csv`。
- 图表：`figures/fig1…fig14`。
- 报告中的数字均来自上述文件。

## 7. 限制

- 目标标签仅来自 18 个地面站，空间覆盖有限；CAMS 网格值系统性低于城市站点观测，未进入主模型。
- 外生变量为香港城市尺度单点，未刻画站点微环境；路边站与一般站差异主要靠站点特征与本地污染物滞后。
- 测试期与训练期存在分布漂移：测试集 PR-AUC 低于验证集；模型需要滚动重训与漂移监测。
- 本项目为研究原型，未接入实时数据流，未做概率校准与成本敏感优化。

## 8. 数据许可与致谢

- 香港 EPD 空气质量监测数据为公开发布数据，使用时请注明来源。
- Open-Meteo（CAMS / ERA5）与 NASA POWER 为公开 API，使用遵循其署名与频率要求。
- 本项目不采集个人数据。

## 9. 仓库

代码仓库：`https://gitee.com/your-account/pm25-warning-hk`（推送后替换为实际地址）。
