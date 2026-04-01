"""
费用特征工程模块 - 提取费用相关特征
"""

import pandas as pd
import numpy as np
from typing import Optional


# 高风险药品大类关键词（用于从医嘱数据判断高风险药品使用）
HIGH_RISK_DRUG_KEYWORDS = [
    '抗生素', '抗菌药', '抗肿瘤', '免疫', '营养', '辅助用药',
    '中药注射', '血制品', '人血白蛋白', '脂肪乳', '氨基酸',
    '胸腺五肽', '核糖核酸', '香菇多糖', '黄芪多糖', '参麦',
]


def extract_cost_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    提取费用相关特征（药品/检查/手术/材料费用占比）

    支持两种模式：
    1. 当 settlement 数据中已有 drug_ratio、lab_ratio 等列时，直接提取
    2. 当 settlement 数据中只有 total_cost 时，尝试从当月医嘱数据聚合计算

    Args:
        df: 结算数据 DataFrame（需包含 total_cost；若有条目级别明细，需传入 orders_df）

    Returns:
        添加了 drug_ratio、lab_ratio、surgery_ratio、material_ratio、other_ratio 列的 DataFrame
    """
    result = df.copy()

    # 检查是否已有费用占比列（直接提取）
    ratio_columns = ['drug_ratio', 'lab_ratio', 'surgery_ratio', 'material_ratio']
    if all(col in result.columns for col in ratio_columns):
        # 已有占比列，确保数值在 0-1 之间
        for col in ratio_columns:
            result[col] = pd.to_numeric(result[col], errors='coerce').fillna(0).clip(0, 1)
        return result

    # 检查是否有条目级别明细（item_type, item_cost 列）
    if 'item_type' in result.columns and 'item_cost' in result.columns:
        # 按 case_id 和 item_type 聚合，计算每个 case 的各类费用占比
        # 先计算每个 case 的总费用
        cost_by_case_type = result.groupby(['case_id', 'item_type'])['item_cost'].sum().reset_index()
        cost_pivot = cost_by_case_type.pivot(
            index='case_id', columns='item_type', values='item_cost'
        ).fillna(0)

        # 计算每个 case 的总费用
        cost_pivot['total'] = cost_pivot.sum(axis=1)

        # 映射占比（根据 item_type 列名推断）
        item_type_mapping = {
            '药品': 'drug_ratio',
            '检查': 'lab_ratio',
            '手术': 'surgery_ratio',
            '材料': 'material_ratio',
        }

        for item_type, ratio_col in item_type_mapping.items():
            if item_type in cost_pivot.columns:
                cost_pivot[ratio_col] = cost_pivot[item_type] / cost_pivot['total'].replace(0, 1)

        # 其他占比 = 1 - (药品 + 检查 + 手术 + 材料)
        known_ratios = sum(
            cost_pivot[col] for col in ['drug_ratio', 'lab_ratio', 'surgery_ratio', 'material_ratio']
            if col in cost_pivot.columns
        )
        cost_pivot['other_ratio'] = (1 - known_ratios).clip(0, 1)

        # 合并到结果
        ratio_cols = ['drug_ratio', 'lab_ratio', 'surgery_ratio', 'material_ratio', 'other_ratio']
        # 确保所有 ratio 列都存在
        for col in ratio_cols:
            if col not in cost_pivot.columns:
                cost_pivot[col] = 0.0
        cost_pivot = cost_pivot[ratio_cols].reset_index()

        if 'case_id' in result.columns:
            result = result.merge(cost_pivot, on='case_id', how='left')
            for col in ratio_cols:
                result[col] = result[col].fillna(0)
    else:
        # 无法计算，设置默认占比列（0占位）
        for col in ['drug_ratio', 'lab_ratio', 'surgery_ratio', 'material_ratio', 'other_ratio']:
            result[col] = 0.0

    return result


def extract_cost_features_with_orders(
    settlement_df: pd.DataFrame,
    orders_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    基于结算数据和当月医嘱数据提取费用占比特征

    Args:
        settlement_df: 历史结算数据 DataFrame
        orders_df: 当月医嘱数据 DataFrame（可选）

    Returns:
        添加了费用占比列的 settlement DataFrame
    """
    result = settlement_df.copy()

    if orders_df is None or orders_df.empty:
        # 无医嘱数据，设置为0
        for col in ['drug_ratio', 'lab_ratio', 'surgery_ratio', 'material_ratio', 'other_ratio']:
            result[col] = 0.0
        return result

    # 按 case_id 和 item_type 聚合医嘱费用
    orders_agg = orders_df.groupby(['case_id', 'item_type'])['item_cost'].sum().reset_index()
    cost_pivot = orders_agg.pivot(
        index='case_id', columns='item_type', values='item_cost'
    ).fillna(0)

    # 计算每个 case 的总费用
    cost_pivot['total'] = cost_pivot.sum(axis=1)

    # 计算各类型费用占比
    item_type_to_ratio = {
        '药品': 'drug_ratio',
        '检查': 'lab_ratio',
        '手术': 'surgery_ratio',
        '材料': 'material_ratio',
    }

    for item_type, ratio_col in item_type_to_ratio.items():
        if item_type in cost_pivot.columns:
            cost_pivot[ratio_col] = cost_pivot[item_type] / cost_pivot['total'].replace(0, 1)

    # 其他占比
    known = sum(cost_pivot[col] for col in item_type_to_ratio.values() if col in cost_pivot.columns)
    cost_pivot['other_ratio'] = (1 - known).clip(0, 1)

    ratio_cols = ['drug_ratio', 'lab_ratio', 'surgery_ratio', 'material_ratio', 'other_ratio']

    # 确保所有 ratio 列都存在（缺少的类型默认0）
    for col in ratio_cols:
        if col not in cost_pivot.columns:
            cost_pivot[col] = 0.0

    cost_subset = cost_pivot[ratio_cols].reset_index()

    # 合并到结算数据（先删除原有的ratio列避免重复）
    existing_ratio_cols = [c for c in ratio_cols if c in result.columns]
    if existing_ratio_cols:
        result = result.drop(columns=existing_ratio_cols)

    result = result.merge(cost_subset, on='case_id', how='left')
    for col in ratio_cols:
        result[col] = pd.to_numeric(result[col], errors='coerce').fillna(0).clip(0, 1)

    return result


def extract_high_risk_drug_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    从当月医嘱数据中提取高风险药品使用标记

    高风险判断依据：
    1. high_risk_drug_flag 列已有（1/0）
    2. item_name 包含高风险药品关键词

    Args:
        df: 当月医嘱数据 DataFrame（需包含 item_name、high_risk_drug_flag 列）

    Returns:
        添加了 high_risk_drug_count（高风险药品使用次数）、has_high_risk_drug（是否有高风险药品）列的 DataFrame
    """
    result = df.copy()

    if 'high_risk_drug_flag' in result.columns:
        # 已有标记列
        result['high_risk_drug_flag'] = pd.to_numeric(result['high_risk_drug_flag'], errors='coerce').fillna(0).astype(int)

        # 按 case_id 统计高风险药品使用情况
        if 'case_id' in result.columns:
            risk_agg = result.groupby('case_id').agg(
                high_risk_drug_count=('high_risk_drug_flag', 'sum'),
                has_high_risk_drug=('high_risk_drug_flag', lambda x: 1 if x.sum() > 0 else 0)
            ).reset_index()
            return risk_agg
        return result

    if 'item_name' not in result.columns:
        # 无可用字段，返回空统计
        if 'case_id' in result.columns:
            return pd.DataFrame(columns=['case_id', 'high_risk_drug_count', 'has_high_risk_drug'])
        return result

    # 通过关键词判断高风险
    def is_high_risk(item_name):
        if pd.isna(item_name):
            return 0
        name_upper = str(item_name).upper()
        for keyword in HIGH_RISK_DRUG_KEYWORDS:
            if keyword.upper() in name_upper:
                return 1
        return 0

    result['hrd_flag'] = result['item_name'].apply(is_high_risk)

    # 按 case_id 汇总
    if 'case_id' in result.columns:
        risk_agg = result.groupby('case_id').agg(
            high_risk_drug_count=('hrd_flag', 'sum'),
            has_high_risk_drug=('hrd_flag', lambda x: 1 if x.sum() > 0 else 0)
        ).reset_index()
        return risk_agg

    return result


def extract_high_risk_drug_features(
    settlement_df: pd.DataFrame,
    orders_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    为结算数据添加高风险药品统计特征（基于当月医嘱数据）

    Args:
        settlement_df: 结算数据 DataFrame
        orders_df: 当月医嘱数据（可选）

    Returns:
        添加了 high_risk_drug_count、has_high_risk_drug 列的 settlement DataFrame
    """
    result = settlement_df.copy()

    if orders_df is None or orders_df.empty:
        result['high_risk_drug_count'] = 0
        result['has_high_risk_drug'] = 0
        return result

    risk_stats = extract_high_risk_drug_flag(orders_df)

    if 'case_id' in result.columns and not risk_stats.empty:
        result = result.merge(risk_stats, on='case_id', how='left')
        result['high_risk_drug_count'] = pd.to_numeric(result['high_risk_drug_count'], errors='coerce').fillna(0).astype(int)
        result['has_high_risk_drug'] = pd.to_numeric(result['has_high_risk_drug'], errors='coerce').fillna(0).astype(int)
    else:
        result['high_risk_drug_count'] = 0
        result['has_high_risk_drug'] = 0

    return result


def extract_cost_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """
    计算同类病组（DRG组）费用偏差特征

    基于 diagnosis_main（前三位诊断码）模拟 DRG 组别，
    计算当前病例费用与同组平均费用的偏差。

    Args:
        df: 结算数据 DataFrame（需包含 diagnosis_main、total_cost 列）

    Returns:
        添加了 drg_group、drg_avg_cost、cost_deviation_ratio 列的 DataFrame
    """
    result = df.copy()

    if 'diagnosis_main' not in result.columns or 'total_cost' not in result.columns:
        result['drg_group'] = 'UNKNOWN'
        result['drg_avg_cost'] = 0.0
        result['cost_deviation_ratio'] = 0.0
        return result

    # 提取 DRG 组（取诊断码前3位作为简化分组）
    result['drg_group'] = result['diagnosis_main'].apply(
        lambda x: str(x)[:3] if pd.notna(x) else 'UNK'
    )

    # 计算同组平均费用
    drg_avg = result.groupby('drg_group')['total_cost'].transform('mean')
    result['drg_avg_cost'] = drg_avg

    # 计算费用偏差率 = (当前费用 - 组平均) / 组平均
    # 正值表示高于平均，负值表示低于平均
    result['cost_deviation_ratio'] = (
        (result['total_cost'] - result['drg_avg_cost']) / result['drg_avg_cost'].replace(0, 1)
    ).fillna(0)

    return result


class CostFeatureExtractor:
    """
    费用特征提取器类
    整合所有费用相关特征提取方法
    """

    def __init__(self):
        """初始化费用特征提取器"""
        pass

    def transform(
        self,
        settlement_df: pd.DataFrame,
        orders_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        对输入的结算数据应用所有费用特征提取

        Args:
            settlement_df: 历史结算数据 DataFrame
            orders_df: 当月医嘱数据 DataFrame（可选）

        Returns:
            添加了所有费用特征的 DataFrame
        """
        result = settlement_df.copy()

        # 费用占比特征（从医嘱数据聚合）
        result = extract_cost_features_with_orders(result, orders_df)

        # 高风险药品特征（从医嘱数据）
        result = extract_high_risk_drug_features(result, orders_df)

        # 费用波动特征（从结算数据）
        result = extract_cost_volatility(result)

        return result

    def get_feature_names(self) -> list:
        """
        返回提取的费用特征名称列表

        Returns:
            特征名称列表
        """
        return [
            'drug_ratio',
            'lab_ratio',
            'surgery_ratio',
            'material_ratio',
            'other_ratio',
            'high_risk_drug_count',
            'has_high_risk_drug',
            'drg_group',
            'drg_avg_cost',
            'cost_deviation_ratio',
        ]
