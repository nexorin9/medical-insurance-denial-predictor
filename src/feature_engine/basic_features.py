"""
基础特征工程模块 - 提取患者统计特征和诊断相关特征
"""

import pandas as pd
from typing import Tuple


def extract_age_group(age: int) -> str:
    """
    将年龄分为：儿童(0-14)、青年(15-44)、中年(45-64)、老年(65+)

    Args:
        age: 患者年龄

    Returns:
        年龄组别字符串
    """
    if age < 0:
        return '未知'
    elif age <= 14:
        return '儿童'
    elif age <= 44:
        return '青年'
    elif age <= 64:
        return '中年'
    else:
        return '老年'


def extract_diagnosis_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    提取诊断相关特征

    Args:
        df: 包含 diagnosis_codes 和 surgery_codes 字段的 DataFrame

    Returns:
        添加了 diagnosis_count、surgery_count、cc_flag 列的 DataFrame
    """
    result = df.copy()

    # 计算诊断数量（逗号分隔的诊断码数量）
    def count_diagnoses(codes_str):
        if pd.isna(codes_str) or codes_str == '':
            return 0
        return len(str(codes_str).split(','))

    # 计算手术数量（逗号分隔的手术码数量）
    def count_surgeries(codes_str):
        if pd.isna(codes_str) or codes_str == '':
            return 0
        return len([c for c in str(codes_str).split(',') if c.strip()])

    result['diagnosis_count'] = result['diagnosis_codes'].apply(count_diagnoses)

    result['surgery_count'] = result['surgery_codes'].apply(count_surgeries)

    # 合并症/并发症标记（cc_flag）
    # 通过诊断码判断是否存在常见合并症/并发症
    # 常见的 CC 相关诊断码前缀（简化判断逻辑）
    CC_CODE_PREFIXES = [
        'E11',  # 2型糖尿病并发症
        'I50',  # 心力衰竭
        'I69',  # 脑血管病后遗症
        'N18',  # 慢性肾病
        'J44',  # 慢性阻塞性肺疾病
        'K29',  # 胃炎/十二指肠炎
        'E87',  # 代谢紊乱
    ]

    def has_cc(diagnosis_codes):
        if pd.isna(diagnosis_codes) or diagnosis_codes == '':
            return 0
        codes_str = str(diagnosis_codes).upper()
        for prefix in CC_CODE_PREFIXES:
            if prefix in codes_str:
                return 1
        return 0

    result['cc_flag'] = result['diagnosis_codes'].apply(has_cc)

    return result


def extract_los_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    提取住院天数相关特征

    Args:
        df: 包含 admit_date 和 discharge_date 字段的 DataFrame

    Returns:
        添加了 los、los_category 列的 DataFrame
    """
    result = df.copy()

    # 确保日期列是 datetime 类型
    if 'admit_date' in result.columns and 'discharge_date' in result.columns:
        admit = pd.to_datetime(result['admit_date'], errors='coerce')
        discharge = pd.to_datetime(result['discharge_date'], errors='coerce')

        # 计算住院天数（出院日期 - 入院日期）
        los = (discharge - admit).dt.days

        # 处理异常值（负数或过大的天数）
        los = los.clip(lower=0)
        los = los.fillna(0).astype(int)

        result['los'] = los

        # 住院天数分类：短期(<7天)、中期(7-14天)、长期(>14天)
        def categorize_los(days):
            if days < 7:
                return '短期'
            elif days <= 14:
                return '中期'
            else:
                return '长期'

        result['los_category'] = result['los'].apply(categorize_los)
    else:
        result['los'] = 0
        result['los_category'] = '未知'

    return result


class BasicFeatureExtractor:
    """
    基础特征提取器类
    整合所有基础特征提取方法
    """

    def __init__(self):
        """初始化特征提取器"""
        pass

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        对输入 DataFrame 应用所有基础特征提取

        Args:
            df: 原始结算数据 DataFrame

        Returns:
            添加了所有基础特征的 DataFrame
        """
        result = df.copy()

        # 提取年龄组
        if 'age' in result.columns:
            result['age_group'] = result['age'].apply(extract_age_group)

        # 提取诊断特征
        result = extract_diagnosis_features(result)

        # 提取住院天数特征
        result = extract_los_features(result)

        return result

    def get_feature_names(self) -> list:
        """
        返回提取的特征名称列表

        Returns:
            特征名称列表
        """
        return ['age_group', 'diagnosis_count', 'surgery_count', 'cc_flag', 'los', 'los_category']