"""
HTML 报告生成模块

生成可交互的 HTML 风险报告，包含统计摘要、风险分布图表和高风险病例详情。
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any

import pandas as pd

logger = logging.getLogger(__name__)


def generate_html_report(
    scored_cases: pd.DataFrame,
    output_path: str,
    title: str = "医保拒付风险预测报告",
    case_details: Optional[pd.DataFrame] = None,
    advice_dict: Optional[Dict[str, List[str]]] = None,
    generate_time: Optional[str] = None
) -> str:
    """
    生成 HTML 格式的风险预测报告

    Args:
        scored_cases: 包含 case_id, probability, risk_tier 列的 DataFrame
        output_path: 输出 HTML 文件路径
        title: 报告标题
        case_details: 包含病例详细信息的 DataFrame（可选）
        advice_dict: case_id -> 建议列表 的字典（可选）
        generate_time: 报告生成时间字符串（可选，默认当前时间）

    Returns:
        生成的 HTML 文件路径

    Raises:
        ValueError: 当 scored_cases 格式不正确时
    """
    # 验证输入数据
    required_cols = ['case_id', 'probability', 'risk_tier']
    for col in required_cols:
        if col not in scored_cases.columns:
            raise ValueError(f"scored_cases 必须包含 {col} 列")

    if generate_time is None:
        generate_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 计算统计摘要
    summary = _calculate_summary(scored_cases)

    # 准备 TOP 20 高风险病例
    top_cases = _prepare_top_cases(
        scored_cases,
        case_details,
        advice_dict,
        n=20
    )

    # 渲染 HTML 模板
    html_content = _render_html_template(
        title=title,
        generate_time=generate_time,
        summary=summary,
        top_cases=top_cases
    )

    # 写入文件
    output_path_obj = Path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path_obj, 'w', encoding='utf-8') as f:
        f.write(html_content)

    logger.info(f"HTML 报告已生成: {output_path}")
    return str(output_path)


def _calculate_summary(scored_cases: pd.DataFrame) -> Dict[str, Any]:
    """
    计算风险统计摘要

    Args:
        scored_cases: 评分后的病例 DataFrame

    Returns:
        包含各项统计数据的字典
    """
    tier_counts = scored_cases['risk_tier'].value_counts()

    high_risk = int(tier_counts.get('高风险', 0))
    medium_risk = int(tier_counts.get('中风险', 0))
    low_risk = int(tier_counts.get('低风险', 0))
    total = len(scored_cases)

    summary = {
        'high_risk': high_risk,
        'medium_risk': medium_risk,
        'low_risk': low_risk,
        'total': total,
        'avg_probability': float(scored_cases['probability'].mean()) if total > 0 else 0.0,
        'max_probability': float(scored_cases['probability'].max()) if total > 0 else 0.0,
        'high_risk_ratio': high_risk / total if total > 0 else 0.0,
    }

    return summary


def _prepare_top_cases(
    scored_cases: pd.DataFrame,
    case_details: Optional[pd.DataFrame],
    advice_dict: Optional[Dict[str, List[str]]],
    n: int = 20
) -> List[Dict[str, Any]]:
    """
    准备 TOP N 高风险病例详情

    Args:
        scored_cases: 评分后的病例 DataFrame
        case_details: 病例详细信息 DataFrame（可选）
        advice_dict: 建议字典（可选）
        n: 返回前 N 个

    Returns:
        病例详情列表
    """
    # 按概率降序排列，取前 N 个
    sorted_cases = scored_cases.sort_values('probability', ascending=False).head(n)

    # 如果有详细信息，合并
    if case_details is not None and len(case_details) > 0:
        # 尝试合并
        merge_col = 'case_id' if 'case_id' in case_details.columns else case_details.columns[0]
        sorted_cases = sorted_cases.merge(
            case_details,
            on='case_id',
            how='left'
        )

    # 转换为字典列表
    result = []
    for _, row in sorted_cases.iterrows():
        case_id = row.get('case_id', '未知')

        case_dict = {
            'case_id': str(case_id),
            'probability': float(row['probability']),
            'risk_tier': str(row['risk_tier']),
            'diagnosis_main': _get_field(row, 'diagnosis_main'),
            'los': _get_field(row, 'los'),
            'total_cost': _get_field(row, 'total_cost'),
            'drug_ratio': _get_field(row, 'drug_ratio', 0.0),
            'high_risk_drug_flag': _get_field(row, 'high_risk_drug_flag', '无'),
            'advice': advice_dict.get(case_id, []) if advice_dict else []
        }
        result.append(case_dict)

    return result


def _get_field(row: pd.Series, field: str, default: Any = None) -> Any:
    """安全获取 DataFrame 行中的字段值"""
    if field in row.index:
        val = row[field]
        if pd.isna(val):
            return default
        return val
    return default


def _render_html_template(
    title: str,
    generate_time: str,
    summary: Dict[str, Any],
    top_cases: List[Dict[str, Any]]
) -> str:
    """
    使用 Jinja2 渲染 HTML 模板

    Args:
        title: 报告标题
        generate_time: 生成时间
        summary: 统计摘要
        top_cases: TOP 病例列表

    Returns:
        渲染后的 HTML 字符串
    """
    try:
        from jinja2 import Environment, FileSystemLoader, select_autoescape

        # 获取模板目录
        template_dir = Path(__file__).parent / 'templates'

        env = Environment(
            loader=FileSystemLoader(str(template_dir)),
            autoescape=select_autoescape(['html', 'xml'])
        )

        template = env.get_template('report.html')

        # 准备 top_cases 的 JSON 数据（用于图表）
        top_cases_json = json.dumps(top_cases, ensure_ascii=False)

        html_content = template.render(
            title=title,
            generate_time=generate_time,
            summary=summary,
            top_cases=top_cases,
            top_cases_json=top_cases_json
        )

        return html_content

    except ImportError:
        logger.warning("Jinja2 未安装，使用内置模板引擎")
        return _render_html_fallback(
            title=title,
            generate_time=generate_time,
            summary=summary,
            top_cases=top_cases
        )


def _render_html_fallback(
    title: str,
    generate_time: str,
    summary: Dict[str, Any],
    top_cases: List[Dict[str, Any]]
) -> str:
    """
    内置模板引擎（Jinja2 不可用时的降级方案）

    Args:
        title: 报告标题
        generate_time: 生成时间
        summary: 统计摘要
        top_cases: TOP 病例列表

    Returns:
        渲染后的 HTML 字符串
    """
    top_cases_json = json.dumps(top_cases, ensure_ascii=False)

    # 简单的字符串替换模板
    html_template = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
    <style>
        body {{ padding: 20px; background-color: #f8f9fa; }}
        .report-header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; border-radius: 10px; margin-bottom: 30px; }}
        .report-header h1 {{ margin: 0; font-size: 1.8rem; font-weight: 600; }}
        .report-header .subtitle {{ opacity: 0.9; margin-top: 10px; }}
        .stat-card {{ background: white; border-radius: 10px; padding: 20px; box-shadow: 0 2px 10px rgba(0,0,0,0.08); margin-bottom: 20px; text-align: center; }}
        .stat-card.high-risk {{ border-left: 4px solid #dc3545; }}
        .stat-card.medium-risk {{ border-left: 4px solid #ffc107; }}
        .stat-card.low-risk {{ border-left: 4px solid #28a745; }}
        .stat-number {{ font-size: 2.5rem; font-weight: 700; color: #333; }}
        .stat-label {{ color: #666; font-size: 0.9rem; margin-top: 5px; }}
        .risk-table {{ background: white; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.08); overflow: hidden; }}
        .risk-table th {{ background-color: #f8f9fa; font-weight: 600; color: #333; border-bottom: 2px solid #dee2e6; }}
        .risk-badge {{ padding: 5px 12px; border-radius: 20px; font-size: 0.85rem; font-weight: 500; }}
        .risk-badge.high {{ background-color: #f8d7da; color: #721c24; }}
        .risk-badge.medium {{ background-color: #fff3cd; color: #856404; }}
        .risk-badge.low {{ background-color: #d4edda; color: #155724; }}
        .advice-item {{ background: #f8f9fa; border-left: 3px solid #667eea; padding: 10px 15px; margin: 8px 0; border-radius: 0 5px 5px 0; font-size: 0.9rem; }}
        .chart-container {{ background: white; border-radius: 10px; padding: 20px; box-shadow: 0 2px 10px rgba(0,0,0,0.08); margin-bottom: 20px; }}
        .no-advice {{ color: #999; font-style: italic; }}
        .probability-bar {{ height: 8px; background-color: #e9ecef; border-radius: 4px; overflow: hidden; }}
        .probability-fill {{ height: 100%; border-radius: 4px; transition: width 0.3s ease; }}
        .probability-fill.high {{ background-color: #dc3545; }}
        .probability-fill.medium {{ background-color: #ffc107; }}
        .probability-fill.low {{ background-color: #28a745; }}
    </style>
</head>
<body>
    <div class="container-fluid">
        <div class="report-header">
            <h1>{title}</h1>
            <div class="subtitle">
                <span>生成时间：{generate_time}</span>
                <span class="ms-3">报告类型：医保拒付风险预测</span>
            </div>
        </div>

        <div class="row mb-4">
            <div class="col-md-3">
                <div class="stat-card high-risk">
                    <div class="stat-number text-danger">{summary['high_risk']}</div>
                    <div class="stat-label">高风险病例</div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="stat-card medium-risk">
                    <div class="stat-number text-warning">{summary['medium_risk']}</div>
                    <div class="stat-label">中风险病例</div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="stat-card low-risk">
                    <div class="stat-number text-success">{summary['low_risk']}</div>
                    <div class="stat-label">低风险病例</div>
                </div>
            </div>
            <div class="col-md-3">
                <div class="stat-card">
                    <div class="stat-number">{summary['total']}</div>
                    <div class="stat-label">总病例数</div>
                </div>
            </div>
        </div>

        <div class="row mb-4">
            <div class="col-md-4">
                <div class="chart-container">
                    <h5 class="mb-3">风险分布</h5>
                    <canvas id="riskPieChart"></canvas>
                </div>
            </div>
            <div class="col-md-8">
                <div class="chart-container">
                    <h5 class="mb-3">TOP 10 高风险病例概率</h5>
                    <canvas id="topRiskBarChart"></canvas>
                </div>
            </div>
        </div>

        <div class="risk-table mb-4">
            <div class="card">
                <div class="card-header bg-white">
                    <h5 class="mb-0">TOP 20 高风险病例详情</h5>
                </div>
                <div class="card-body p-0">
                    <div class="table-responsive">
                        <table class="table table-hover mb-0">
                            <thead>
                                <tr>
                                    <th>排名</th>
                                    <th>病例ID</th>
                                    <th>风险概率</th>
                                    <th>风险等级</th>
                                    <th>主要诊断</th>
                                    <th>住院天数</th>
                                    <th>总费用</th>
                                    <th>药品占比</th>
                                    <th>高风险药品</th>
                                    <th>整改建议</th>
                                </tr>
                            </thead>
                            <tbody>
                                {''.join(_render_case_row(case, idx) for idx, case in enumerate(top_cases))}
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>
        </div>

        <div class="row">
            <div class="col-md-12">
                <div class="chart-container">
                    <h5 class="mb-3">统计信息</h5>
                    <div class="row">
                        <div class="col-md-4">
                            <p class="mb-1"><strong>平均风险概率：</strong> {summary['avg_probability']*100:.2f}%</p>
                        </div>
                        <div class="col-md-4">
                            <p class="mb-1"><strong>最高风险概率：</strong> {summary['max_probability']*100:.2f}%</p>
                        </div>
                        <div class="col-md-4">
                            <p class="mb-1"><strong>高风险占比：</strong> {summary['high_risk_ratio']*100:.1f}%</p>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <div class="text-center text-muted mt-4 mb-2">
            <small>本报告由 医保拒付预测警报器 自动生成 | 仅供内部参考</small>
        </div>
    </div>

    <script>
        const pieCtx = document.getElementById('riskPieChart').getContext('2d');
        new Chart(pieCtx, {{
            type: 'pie',
            data: {{
                labels: ['高风险', '中风险', '低风险'],
                datasets: [{{
                    data: [{summary['high_risk']}, {summary['medium_risk']}, {summary['low_risk']}],
                    backgroundColor: ['#dc3545', '#ffc107', '#28a745'],
                    borderWidth: 0
                }}]
            }},
            options: {{ responsive: true, plugins: {{ legend: {{ position: 'bottom' }} }} }}
        }});

        const topCasesData = {top_cases_json};
        const top10 = topCasesData.slice(0, 10);
        const barCtx = document.getElementById('topRiskBarChart').getContext('2d');
        new Chart(barCtx, {{
            type: 'bar',
            data: {{
                labels: top10.map(c => c.case_id),
                datasets: [{{
                    label: '拒付概率',
                    data: top10.map(c => (c.probability * 100).toFixed(1)),
                    backgroundColor: top10.map(c => {{
                        if (c.risk_tier === '高风险') return '#dc3545';
                        if (c.risk_tier === '中风险') return '#ffc107';
                        return '#28a745';
                    }}),
                    borderRadius: 4
                }}]
            }},
            options: {{
                responsive: true,
                scales: {{
                    y: {{ beginAtZero: true, max: 100, title: {{ display: true, text: '概率 (%)' }} }},
                    x: {{ title: {{ display: true, text: '病例ID' }} }}
                }},
                plugins: {{ legend: {{ display: false }} }}
            }}
        }});
    </script>
</body>
</html>'''

    return html_template


def _render_case_row(case: Dict[str, Any], idx: int) -> str:
    """渲染单个病例行"""
    prob_pct = case['probability'] * 100
    drug_pct = (case.get('drug_ratio', 0) or 0) * 100

    tier_class = 'high' if case['risk_tier'] == '高风险' else ('medium' if case['risk_tier'] == '中风险' else 'low')
    prob_bar_class = tier_class

    advice_html = ''
    if case.get('advice'):
        advice_items = ''.join(f'<li class="advice-item">{a}</li>' for a in case['advice'][:2])
        advice_html = f'<ul class="list-unstyled mb-0 small">{advice_items}</ul>'
    else:
        advice_html = '<span class="no-advice">暂无建议</span>'

    los = case.get('los') or '-'
    total_cost = case.get('total_cost')
    total_cost_str = f'{total_cost:.2f}' if total_cost else '-'

    return f'''
                                <tr>
                                    <td>{idx + 1}</td>
                                    <td><strong>{case['case_id']}</strong></td>
                                    <td>
                                        <div class="d-flex align-items-center">
                                            <span class="me-2">{prob_pct:.1f}%</span>
                                            <div class="probability-bar" style="width: 60px;">
                                                <div class="probability-fill {prob_bar_class}" style="width: {prob_pct}%"></div>
                                            </div>
                                        </div>
                                    </td>
                                    <td><span class="risk-badge {tier_class}">{case['risk_tier']}</span></td>
                                    <td>{case.get('diagnosis_main') or '未知'}</td>
                                    <td>{los}</td>
                                    <td>{total_cost_str}</td>
                                    <td>{drug_pct:.1f}%{' ⚠️' if drug_pct > 50 else ''}</td>
                                    <td>{case.get('high_risk_drug_flag') or '无'}</td>
                                    <td>{advice_html}</td>
                                </tr>'''