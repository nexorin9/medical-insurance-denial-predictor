# 医保拒付预测警报器

基于当月医嘱数据，滚动预测每个病例的结算风险（拒付/低偿概率），输出按风险排序的"明日清单" + LLM 整改建议，让医师在结算前改行为。

## 功能说明

- **输入数据**：CSV/Excel 历史结算数据 + 当月医嘱数据
- **输出**：
  - HTML 风险报告（可交互，包含统计摘要和高风险病例详情）
  - CLI 摘要（处理病例数、风险分布、TOP 风险病例）
  - Excel 风险清单（供医务科进一步处理）

## 输入数据格式

### 历史结算数据（historical_settlement_*.csv）

| 字段 | 类型 | 说明 |
|------|------|------|
| case_id | string | 病例唯一标识 |
| patient_id | string | 患者唯一标识 |
| age | int | 年龄 |
| gender | string | 性别（M/F） |
| admit_date | date | 入院日期 |
| discharge_date | date | 出院日期 |
| diagnosis_main | string | 主诊断名称 |
| diagnosis_codes | string | 诊断码（多码用分号分隔） |
| surgery_codes | string | 手术码（多码用分号分隔，无则为空） |
| total_cost | float | 总费用 |
| settlement_result | string | 结算结果（正常/拒付/低偿） |

### 当月医嘱数据（monthly_order_*.csv）

| 字段 | 类型 | 说明 |
|------|------|------|
| case_id | string | 病例唯一标识 |
| order_date | date | 医嘱日期 |
| item_type | string | 项目类型（药品/检查/手术/材料等） |
| item_name | string | 项目名称 |
| item_cost | float | 项目费用 |
| high_risk_drug_flag | int | 高风险药品标记（0/1） |

## 输出格式

### HTML 报告

包含：
- 报告标题和生成时间
- 风险统计摘要（高/中/低风险病例数）
- TOP 20 高风险病例详情表格
- 风险分布饼图
- TOP 10 高风险病例概率条形图

### Excel 清单

导出医务科可进一步处理的风险病例列表。

## 使用示例

### 完整流程（训练 + 预测 + 报告）

```bash
python -m src.main --history data/historical_settlement_100.csv --orders data/monthly_orders_50.csv --output output/
```

### 只训练模型

```bash
python -m src.main --history data/historical_settlement_100.csv --orders data/monthly_orders_50.csv --train-only
```

### 只做预测（使用已有模型）

```bash
python -m src.main --history data/historical_settlement_100.csv --orders data/monthly_orders_50.csv --predict-only
```

## 技术栈

- **Python 3.8+**
- **pandas / numpy**：数据处理
- **scikit-learn / lightgbm**：机器学习模型
- **openai / anthropic**：LLM 整改建议生成（可选，未设置 API KEY 时自动降级为规则模板）
- **jinja2**：HTML 报告模板
- **plotly**：交互式图表
- **joblib**：模型序列化

## 安装

```bash
pip install -r requirements.txt
```

## 配置

LLM 整改建议功能需要 OpenAI API Key（可选）：

```bash
cp .env.example .env
# 编辑 .env，填入您的 API KEY
```

**若未设置 API KEY，系统将自动降级为规则模板建议，不影响核心预测功能。**

## 数据隐私说明

- 所有输入数据均为医院内部数据，**不应上传到第三方**
- 本项目示例数据均为脱敏模拟数据，无真实患者信息
- 代码中的数据处理**不持久化任何原始数据**

## 项目结构

```
medical-insurance-denial-predictor/
├── src/
│   ├── data_loader/       # 数据加载模块
│   ├── feature_engine/     # 特征工程模块
│   ├── model/             # 模型训练与评估
│   ├── risk_scorer/       # 风险分层模块
│   ├── llm_advisor/       # LLM 整改建议生成
│   └── report_generator/   # HTML/Excel 报告生成
├── tests/                  # 单元测试
├── data/                   # 示例数据
├── output/                 # 输出报告目录
├── requirements.txt
└── README.md
```

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
