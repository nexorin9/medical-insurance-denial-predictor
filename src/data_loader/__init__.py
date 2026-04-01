"""
数据加载模块 - 读取历史结算数据和当月医嘱数据
支持 CSV/Excel 格式
"""

import pandas as pd
import os
from typing import Optional


def load_settlement_data(file_path: str) -> pd.DataFrame:
    """
    读取历史结算数据，支持 CSV 和 Excel 格式

    Args:
        file_path: 数据文件路径（.csv 或 .xlsx/.xls）

    Returns:
        pandas DataFrame

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 文件格式不支持
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.csv':
        df = pd.read_csv(file_path)
    elif ext in ['.xlsx', '.xls']:
        df = pd.read_excel(file_path)
    else:
        raise ValueError(f"不支持的文件格式: {ext}，仅支持 .csv, .xlsx, .xls")

    return df


def load_order_data(file_path: str) -> pd.DataFrame:
    """
    读取当月医嘱数据，支持 CSV 和 Excel 格式

    Args:
        file_path: 数据文件路径（.csv 或 .xlsx/.xls）

    Returns:
        pandas DataFrame

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 文件格式不支持
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.csv':
        df = pd.read_csv(file_path)
    elif ext in ['.xlsx', '.xls']:
        df = pd.read_excel(file_path)
    else:
        raise ValueError(f"不支持的文件格式: {ext}，仅支持 .csv, .xlsx, .xls")

    return df


SETTLEMENT_REQUIRED_FIELDS = [
    'case_id', 'patient_id', 'age', 'gender', 'admit_date', 'discharge_date',
    'diagnosis_main', 'diagnosis_codes', 'surgery_codes', 'total_cost', 'settlement_result'
]


def validate_settlement_schema(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """
    验证历史结算数据是否包含必需字段

    Args:
        df: 结算数据 DataFrame

    Returns:
        tuple: (是否通过验证, 缺失字段列表)
    """
    missing_fields = []
    for field in SETTLEMENT_REQUIRED_FIELDS:
        if field not in df.columns:
            missing_fields.append(field)

    if missing_fields:
        return False, missing_fields
    return True, []


ORDER_REQUIRED_FIELDS = [
    'case_id', 'order_date', 'item_type', 'item_name', 'item_cost', 'high_risk_drug_flag'
]


def validate_order_schema(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """
    验证当月医嘱数据是否包含必需字段

    Args:
        df: 医嘱数据 DataFrame

    Returns:
        tuple: (是否通过验证, 缺失字段列表)
    """
    missing_fields = []
    for field in ORDER_REQUIRED_FIELDS:
        if field not in df.columns:
            missing_fields.append(field)

    if missing_fields:
        return False, missing_fields
    return True, []
