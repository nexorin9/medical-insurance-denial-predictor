"""
数据加载模块单元测试
"""

import pytest
import pandas as pd
import os
import sys

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_loader import (
    load_settlement_data,
    load_order_data,
    validate_settlement_schema,
    validate_order_schema
)


class TestLoadSettlementData:
    """测试 load_settlement_data 函数"""

    def test_load_csv(self, tmp_path):
        """测试 CSV 文件读取"""
        # 创建测试 CSV 文件
        csv_file = tmp_path / "test_settlement.csv"
        test_data = pd.DataFrame({
            'case_id': ['C001', 'C002'],
            'patient_id': ['P001', 'P002'],
            'age': [45, 60],
            'gender': ['M', 'F'],
            'admit_date': ['2024-01-01', '2024-01-02'],
            'discharge_date': ['2024-01-05', '2024-01-08'],
            'diagnosis_main': ['肺炎', '糖尿病'],
            'diagnosis_codes': ['J18.9', 'E11.9'],
            'surgery_codes': ['', '78.59'],
            'total_cost': [5000.0, 12000.0],
            'settlement_result': ['正常', '拒付']
        })
        test_data.to_csv(csv_file, index=False)

        # 测试读取
        df = load_settlement_data(str(csv_file))
        assert len(df) == 2
        assert 'case_id' in df.columns
        assert df.loc[0, 'case_id'] == 'C001'

    def test_load_excel(self, tmp_path):
        """测试 Excel 文件读取"""
        excel_file = tmp_path / "test_settlement.xlsx"
        test_data = pd.DataFrame({
            'case_id': ['C001'],
            'patient_id': ['P001'],
            'age': [45],
            'gender': ['M'],
            'admit_date': ['2024-01-01'],
            'discharge_date': ['2024-01-05'],
            'diagnosis_main': ['肺炎'],
            'diagnosis_codes': ['J18.9'],
            'surgery_codes': [''],
            'total_cost': [5000.0],
            'settlement_result': ['正常']
        })
        test_data.to_excel(excel_file, index=False)

        df = load_settlement_data(str(excel_file))
        assert len(df) == 1
        assert df.loc[0, 'case_id'] == 'C001'

    def test_file_not_found(self):
        """测试文件不存在时抛出异常"""
        with pytest.raises(FileNotFoundError):
            load_settlement_data('/nonexistent/file.csv')

    def test_unsupported_format(self, tmp_path):
        """测试不支持的文件格式"""
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("test")
        with pytest.raises(ValueError):
            load_settlement_data(str(txt_file))


class TestLoadOrderData:
    """测试 load_order_data 函数"""

    def test_load_csv(self, tmp_path):
        """测试 CSV 文件读取"""
        csv_file = tmp_path / "test_order.csv"
        test_data = pd.DataFrame({
            'case_id': ['C001', 'C002'],
            'order_date': ['2024-01-03', '2024-01-04'],
            'item_type': ['药品', '检查'],
            'item_name': ['头孢克肟', '血常规'],
            'item_cost': [150.0, 30.0],
            'high_risk_drug_flag': [0, 0]
        })
        test_data.to_csv(csv_file, index=False)

        df = load_order_data(str(csv_file))
        assert len(df) == 2
        assert 'case_id' in df.columns

    def test_load_excel(self, tmp_path):
        """测试 Excel 文件读取"""
        excel_file = tmp_path / "test_order.xlsx"
        test_data = pd.DataFrame({
            'case_id': ['C001'],
            'order_date': ['2024-01-03'],
            'item_type': ['药品'],
            'item_name': ['头孢克肟'],
            'item_cost': [150.0],
            'high_risk_drug_flag': [0]
        })
        test_data.to_excel(excel_file, index=False)

        df = load_order_data(str(excel_file))
        assert len(df) == 1

    def test_file_not_found(self):
        """测试文件不存在时抛出异常"""
        with pytest.raises(FileNotFoundError):
            load_order_data('/nonexistent/file.csv')


class TestValidateSettlementSchema:
    """测试 validate_settlement_schema 函数"""

    def test_valid_schema(self):
        """测试有效字段通过验证"""
        df = pd.DataFrame({
            'case_id': ['C001'],
            'patient_id': ['P001'],
            'age': [45],
            'gender': ['M'],
            'admit_date': ['2024-01-01'],
            'discharge_date': ['2024-01-05'],
            'diagnosis_main': ['肺炎'],
            'diagnosis_codes': ['J18.9'],
            'surgery_codes': [''],
            'total_cost': [5000.0],
            'settlement_result': ['正常']
        })
        is_valid, missing = validate_settlement_schema(df)
        assert is_valid is True
        assert missing == []

    def test_missing_fields(self):
        """测试缺失字段返回缺失列表"""
        df = pd.DataFrame({
            'case_id': ['C001'],
            'patient_id': ['P001']
            # 缺少其他必需字段
        })
        is_valid, missing = validate_settlement_schema(df)
        assert is_valid is False
        assert 'age' in missing
        assert 'gender' in missing
        assert 'settlement_result' in missing


class TestValidateOrderSchema:
    """测试 validate_order_schema 函数"""

    def test_valid_schema(self):
        """测试有效字段通过验证"""
        df = pd.DataFrame({
            'case_id': ['C001'],
            'order_date': ['2024-01-03'],
            'item_type': ['药品'],
            'item_name': ['头孢克肟'],
            'item_cost': [150.0],
            'high_risk_drug_flag': [0]
        })
        is_valid, missing = validate_order_schema(df)
        assert is_valid is True
        assert missing == []

    def test_missing_fields(self):
        """测试缺失字段返回缺失列表"""
        df = pd.DataFrame({
            'case_id': ['C001'],
            'item_name': ['头孢克肟']
            # 缺少其他必需字段
        })
        is_valid, missing = validate_order_schema(df)
        assert is_valid is False
        assert 'order_date' in missing
        assert 'high_risk_drug_flag' in missing


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
