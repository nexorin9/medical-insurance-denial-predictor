# Medical Insurance Denial Predictor

Based on monthly order data, this tool continuously predicts settlement risk (denial/underpayment probability) for each case, outputting a risk-ranked "Tomorrow's List" along with LLM-generated remediation suggestions, enabling physicians to modify behavior before settlement.

## Features

- **Input data**: CSV/Excel historical settlement data + current month order data
- **Output**:
  - HTML risk report (interactive, with statistical summary and high-risk case details)
  - CLI summary (cases processed, risk distribution, TOP risk cases)
  - Excel risk list (for further processing by medical affairs department)

## Input Data Format

### Historical Settlement Data (historical_settlement_*.csv)

| Field | Type | Description |
|-------|------|-------------|
| case_id | string | Unique case identifier |
| patient_id | string | Unique patient identifier |
| age | int | Age |
| gender | string | Gender (M/F) |
| admit_date | date | Admission date |
| discharge_date | date | Discharge date |
| diagnosis_main | string | Main diagnosis name |
| diagnosis_codes | string | Diagnosis codes (semicolon-separated for multiple) |
| surgery_codes | string | Surgery codes (semicolon-separated for multiple, empty if none) |
| total_cost | float | Total cost |
| settlement_result | string | Settlement result (normal/denial/underpayment) |

### Current Month Order Data (monthly_order_*.csv)

| Field | Type | Description |
|-------|------|-------------|
| case_id | string | Unique case identifier |
| order_date | date | Order date |
| item_type | string | Item type (drug/exam/surgery/material/etc.) |
| item_name | string | Item name |
| item_cost | float | Item cost |
| high_risk_drug_flag | int | High-risk drug flag (0/1) |

## Output Format

### HTML Report

Contains:
- Report title and generation timestamp
- Risk statistics summary (high/medium/low risk case counts)
- TOP 20 high-risk case details table
- Risk distribution pie chart
- TOP 10 high-risk case probability bar chart

### Excel List

Exports risk cases for further processing by the medical affairs department.

## Usage Examples

### Full Pipeline (Training + Prediction + Report)

```bash
python -m src.main --history data/historical_settlement_100.csv --orders data/monthly_orders_50.csv --output output/
```

### Training Only

```bash
python -m src.main --history data/historical_settlement_100.csv --orders data/monthly_orders_50.csv --train-only
```

### Prediction Only (Using Existing Model)

```bash
python -m src.main --history data/historical_settlement_100.csv --orders data/monthly_orders_50.csv --predict-only
```

## Tech Stack

- **Python 3.8+**
- **pandas / numpy**: Data processing
- **scikit-learn / lightgbm**: Machine learning models
- **openai / anthropic**: LLM remediation suggestions (optional; auto-degrades to rule-based templates when API key is not set)
- **jinja2**: HTML report templates
- **plotly**: Interactive charts
- **joblib**: Model serialization

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

LLM remediation suggestions require an OpenAI API Key (optional):

```bash
cp .env.example .env
# Edit .env and fill in your API KEY
```

**If no API KEY is set, the system will automatically degrade to rule-based template suggestions without affecting the core prediction functionality.**

## Data Privacy

- All input data is hospital internal data and **should not be uploaded to third parties**
- Sample data in this project is all desensitized simulated data with no real patient information
- Data processing in the code **does not persist any raw data**

## Project Structure

```
medical-insurance-denial-predictor/
├── src/
│   ├── data_loader/       # Data loading module
│   ├── feature_engine/     # Feature engineering module
│   ├── model/             # Model training and evaluation
│   ├── risk_scorer/       # Risk scoring module
│   ├── llm_advisor/       # LLM remediation suggestion generator
│   └── report_generator/   # HTML/Excel report generation
├── tests/                  # Unit tests
├── data/                   # Sample data
├── output/                 # Output reports directory
├── requirements.txt
└── README.md
```

---

## Support the Author

If you find this project helpful, feel free to buy me a coffee! ☕

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Chain | Address |
|-------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
