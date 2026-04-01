"""
Excel 导出模块

将风险预测结果导出为 Excel 格式，供医务科进一步处理。
"""

import logging
from pathlib import Path
from typing import Optional, List, Dict, Any

import pandas as pd

logger = logging.getLogger(__name__)


def generate_excel_export(
    scored_cases: pd.DataFrame,
    output_path: str,
    case_details: Optional[pd.DataFrame] = None,
    advice_dict: Optional[Dict[str, List[str]]] = None,
    include_summary: bool = True
) -> str:
    """
    生成 Excel 格式的风险清单

    Args:
        scored_cases: 包含 case_id, probability, risk_tier 列的 DataFrame
        output_path: 输出 Excel 文件路径
        case_details: 包含病例详细信息的 DataFrame（可选）
        advice_dict: case_id -> 建议列表 的字典（可选）
        include_summary: 是否包含摘要工作表

    Returns:
        生成的 Excel 文件路径

    Raises:
        ValueError: 当 scored_cases 格式不正确时
    """
    # 验证输入数据
    required_cols = ['case_id', 'probability', 'risk_tier']
    for col in required_cols:
        if col not in scored_cases.columns:
            raise ValueError(f"scored_cases 必须包含 {col} 列")

    output_path_obj = Path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)

    # 准备 Excel writer
    with pd.ExcelWriter(output_path_obj, engine='openpyxl') as writer:
        # Sheet 1: 高风险病例
        high_risk_df = _prepare_export_df(
            scored_cases,
            case_details,
            advice_dict,
            filter_tier='高风险'
        )
        high_risk_df.to_excel(writer, sheet_name='高风险病例', index=False)

        # Sheet 2: 全部病例
        all_cases_df = _prepare_export_df(
            scored_cases,
            case_details,
            advice_dict
        )
        all_cases_df.to_excel(writer, sheet_name='全部病例', index=False)

        # Sheet 3: 统计摘要
        if include_summary:
            summary_df = _create_summary_df(scored_cases)
            summary_df.to_excel(writer, sheet_name='统计摘要', index=False)

    logger.info(f"Excel 报告已生成: {output_path}")
    return str(output_path)


def _prepare_export_df(
    scored_cases: pd.DataFrame,
    case_details: Optional[pd.DataFrame],
    advice_dict: Optional[Dict[str, List[str]]],
    filter_tier: Optional[str] = None
) -> pd.DataFrame:
    """
    准备导出的 DataFrame

    Args:
        scored_cases: 评分后的病例 DataFrame
        case_details: 病例详细信息（可选）
        advice_dict: 建议字典（可选）
        filter_tier: 如果指定，只包含该风险等级的病例

    Returns:
        准备导出的 DataFrame
    """
    # 复制避免修改原数据
    df = scored_cases.copy()

    # 按概率降序排列
    df = df.sort_values('probability', ascending=False)

    # 过滤风险等级
    if filter_tier:
        df = df[df['risk_tier'] == filter_tier]

    # 合并详细信息
    if case_details is not None and len(case_details) > 0:
        merge_col = 'case_id' if 'case_id' in case_details.columns else case_details.columns[0]
        df = df.merge(case_details, on='case_id', how='left')

    # 添加概率百分比列
    df['probability_pct'] = df['probability'].apply(lambda x: f"{x*100:.1f}%")

    # 添加建议列
    if advice_dict:
        df['整改建议'] = df['case_id'].apply(
            lambda x: '\n'.join(advice_dict.get(x, ['暂无建议']))
        )

    # 重命名列为中文
    column_names = {
        'case_id': '病例ID',
        'probability': '拒付概率',
        'probability_pct': '拒付概率(%)',
        'risk_tier': '风险等级',
        'diagnosis_main': '主要诊断',
        'diagnosis_codes': '诊断编码',
        'surgery_codes': '手术编码',
        'los': '住院天数',
        'total_cost': '总费用',
        'drug_ratio': '药品占比',
        'lab_ratio': '检查占比',
        'surgery_ratio': '手术占比',
        'material_ratio': '材料占比',
        'high_risk_drug_flag': '高风险药品',
        'cc_flag': '合并症标记',
        'patient_denial_history': '历史拒付次数',
        'admit_date': '入院日期',
        'discharge_date': '出院日期',
        'age': '年龄',
        'gender': '性别',
    }

    # 只重命名存在的列
    for old_name, new_name in column_names.items():
        if old_name in df.columns:
            df = df.rename(columns={old_name: new_name})

    # 调整列顺序（把最重要的列放前面）
    priority_cols = ['病例ID', '风险等级', '拒付概率(%)', '拒付概率', '主要诊断', '住院天数', '总费用', '药品占比']
    ordered_cols = [col for col in priority_cols if col in df.columns]

    # 添加其余列
    for col in df.columns:
        if col not in priority_cols:
            ordered_cols.append(col)

    # 只保留存在的列
    ordered_cols = [col for col in ordered_cols if col in df.columns]

    return df[ordered_cols]


def _create_summary_df(scored_cases: pd.DataFrame) -> pd.DataFrame:
    """
    创建统计摘要 DataFrame

    Args:
        scored_cases: 评分后的病例 DataFrame

    Returns:
        统计摘要 DataFrame
    """
    tier_counts = scored_cases['risk_tier'].value_counts()

    total = len(scored_cases)
    high_risk = int(tier_counts.get('高风险', 0))
    medium_risk = int(tier_counts.get('中风险', 0))
    low_risk = int(tier_counts.get('低风险', 0))

    avg_prob = scored_cases['probability'].mean()
    max_prob = scored_cases['probability'].max()
    min_prob = scored_cases['probability'].min()

    summary_data = [
        ['指标', '数值'],
        ['总病例数', total],
        ['高风险病例数', high_risk],
        ['中风险病例数', medium_risk],
        ['低风险病例数', low_risk],
        ['高风险占比', f'{high_risk/total*100:.1f}%' if total > 0 else '0%'],
        ['中风险占比', f'{medium_risk/total*100:.1f}%' if total > 0 else '0%'],
        ['低风险占比', f'{low_risk/total*100:.1f}%' if total > 0 else '0%'],
        ['平均拒付概率', f'{avg_prob*100:.2f}%'],
        ['最高拒付概率', f'{max_prob*100:.2f}%'],
        ['最低拒付概率', f'{min_prob*100:.2f}%'],
    ]

    return pd.DataFrame(summary_data[1:], columns=summary_data[0])