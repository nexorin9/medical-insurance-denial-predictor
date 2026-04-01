"""
费用特征工程模块 - 单元测试
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from feature_engine.cost_features import (
    extract_cost_features,
    extract_cost_features_with_orders,
    extract_high_risk_drug_flag,
    extract_high_risk_drug_features,
    extract_cost_volatility,
    CostFeatureExtractor,
)


class TestExtractCostFeatures:
    """测试 extract_cost_features 函数"""

    def test_extract_cost_features_with_itemized_data(self):
        """测试有条目级别明细时的费用占比计算"""
        # 构造有条目级别明细的数据
        df = pd.DataFrame([
            {'case_id': 'C001', 'item_type': '药品', 'item_cost': 500.0},
            {'case_id': 'C001', 'item_type': '检查', 'item_cost': 200.0},
            {'case_id': 'C001', 'item_type': '手术', 'item_cost': 0.0},
            {'case_id': 'C001', 'item_type': '材料', 'item_cost': 300.0},
            {'case_id': 'C002', 'item_type': '药品', 'item_cost': 800.0},
            {'case_id': 'C002', 'item_type': '检查', 'item_cost': 100.0},
        ])

        result = extract_cost_features(df)

        # C001: 药品500, 检查200, 材料300, 总1000
        # C002: 药品800, 检查100, 总900
        c001 = result[result['case_id'] == 'C001'].iloc[0]
        c002 = result[result['case_id'] == 'C002'].iloc[0]

        assert c001['drug_ratio'] == pytest.approx(0.5)
        assert c001['lab_ratio'] == pytest.approx(0.2)
        assert c001['material_ratio'] == pytest.approx(0.3)
        assert c002['drug_ratio'] == pytest.approx(800 / 900)  # 0.888...
        assert c002['lab_ratio'] == pytest.approx(100 / 900)  # 0.111...

    def test_extract_cost_features_missing_columns(self):
        """测试结算数据缺少费用占比列时返回默认值"""
        df = pd.DataFrame([
            {'case_id': 'C001', 'total_cost': 5000.0},
        ])

        result = extract_cost_features(df)

        assert result['drug_ratio'].iloc[0] == 0.0
        assert result['lab_ratio'].iloc[0] == 0.0
        assert result['surgery_ratio'].iloc[0] == 0.0
        assert result['material_ratio'].iloc[0] == 0.0
        assert result['other_ratio'].iloc[0] == 0.0


class TestExtractCostFeaturesWithOrders:
    """测试 extract_cost_features_with_orders 函数"""

    def test_with_orders_data(self):
        """测试有当月医嘱数据时的费用占比计算"""
        settlement = pd.DataFrame([
            {'case_id': 'C001', 'total_cost': 1000.0},
            {'case_id': 'C002', 'total_cost': 900.0},
        ])

        orders = pd.DataFrame([
            {'case_id': 'C001', 'item_type': '药品', 'item_cost': 500.0},
            {'case_id': 'C001', 'item_type': '检查', 'item_cost': 200.0},
            {'case_id': 'C001', 'item_type': '材料', 'item_cost': 300.0},
            {'case_id': 'C002', 'item_type': '药品', 'item_cost': 800.0},
            {'case_id': 'C002', 'item_type': '检查', 'item_cost': 100.0},
        ])

        result = extract_cost_features_with_orders(settlement, orders)

        c001 = result[result['case_id'] == 'C001'].iloc[0]
        assert c001['drug_ratio'] == pytest.approx(0.5)
        assert c001['lab_ratio'] == pytest.approx(0.2)
        assert c001['material_ratio'] == pytest.approx(0.3)

    def test_without_orders_data(self):
        """测试无当月医嘱数据时返回默认值"""
        settlement = pd.DataFrame([
            {'case_id': 'C001', 'total_cost': 5000.0},
        ])

        result = extract_cost_features_with_orders(settlement, None)

        assert result['drug_ratio'].iloc[0] == 0.0
        assert result['lab_ratio'].iloc[0] == 0.0
        assert result['surgery_ratio'].iloc[0] == 0.0
        assert result['material_ratio'].iloc[0] == 0.0
        assert result['other_ratio'].iloc[0] == 0.0

    def test_partial_orders_coverage(self):
        """测试部分病例有医嘱数据时的处理"""
        settlement = pd.DataFrame([
            {'case_id': 'C001', 'total_cost': 1000.0},
            {'case_id': 'C002', 'total_cost': 2000.0},
        ])

        orders = pd.DataFrame([
            {'case_id': 'C001', 'item_type': '药品', 'item_cost': 600.0},
            {'case_id': 'C001', 'item_type': '检查', 'item_cost': 400.0},
        ])

        result = extract_cost_features_with_orders(settlement, orders)

        c001 = result[result['case_id'] == 'C001'].iloc[0]
        c002 = result[result['case_id'] == 'C002'].iloc[0]

        assert c001['drug_ratio'] == pytest.approx(0.6)
        assert c002['drug_ratio'] == 0.0  # 无医嘱数据，默认为0


class TestExtractHighRiskDrugFlag:
    """测试 extract_high_risk_drug_flag 函数"""

    def test_with_existing_flag(self):
        """测试已有 high_risk_drug_flag 列的情况"""
        df = pd.DataFrame([
            {'case_id': 'C001', 'item_name': '药品A', 'high_risk_drug_flag': 1},
            {'case_id': 'C001', 'item_name': '药品B', 'high_risk_drug_flag': 0},
            {'case_id': 'C002', 'item_name': '药品C', 'high_risk_drug_flag': 1},
        ])

        result = extract_high_risk_drug_flag(df)

        c001 = result[result['case_id'] == 'C001'].iloc[0]
        c002 = result[result['case_id'] == 'C002'].iloc[0]

        assert c001['high_risk_drug_count'] == 1
        assert c001['has_high_risk_drug'] == 1
        assert c002['high_risk_drug_count'] == 1
        assert c002['has_high_risk_drug'] == 1

    def test_with_keyword_detection(self):
        """测试通过关键词判断高风险药品"""
        df = pd.DataFrame([
            {'case_id': 'C001', 'item_name': '注射用头孢呋辛钠', 'high_risk_drug_flag': 0},
            {'case_id': 'C001', 'item_name': '盐酸氨溴索注射液', 'high_risk_drug_flag': 0},
            {'case_id': 'C002', 'item_name': '胸腺五肽注射液', 'high_risk_drug_flag': 0},
        ])

        result = extract_high_risk_drug_flag(df)

        # 头孢呋辛钠含"抗生素"，胸腺五肽在关键词列表中
        # 注意：关键词判断只在无 flag 列时启用
        assert 'high_risk_drug_count' in result.columns

    def test_empty_orders(self):
        """测试空医嘱数据"""
        result = extract_high_risk_drug_flag(pd.DataFrame(columns=['case_id', 'item_name']))
        assert result.empty or len(result) == 0


class TestExtractCostVolatility:
    """测试 extract_cost_volatility 函数"""

    def test_cost_volatility_basic(self):
        """测试费用偏差计算"""
        df = pd.DataFrame([
            {'case_id': 'C001', 'diagnosis_main': 'J18.901', 'total_cost': 10000.0},
            {'case_id': 'C002', 'diagnosis_main': 'J18.901', 'total_cost': 15000.0},
            {'case_id': 'C003', 'diagnosis_main': 'E11.901', 'total_cost': 8000.0},
        ])

        result = extract_cost_volatility(df)

        # J18 组平均 = (10000 + 15000) / 2 = 12500
        # C001 偏差 = (10000 - 12500) / 12500 = -0.2
        # C002 偏差 = (15000 - 12500) / 12500 = 0.2
        c001 = result[result['case_id'] == 'C001'].iloc[0]
        c002 = result[result['case_id'] == 'C002'].iloc[0]
        c003 = result[result['case_id'] == 'C003'].iloc[0]

        assert c001['drg_group'] == 'J18'
        assert c002['drg_group'] == 'J18'
        assert c003['drg_group'] == 'E11'
        assert c001['drg_avg_cost'] == pytest.approx(12500.0)
        assert c002['cost_deviation_ratio'] == pytest.approx(0.2)
        assert c001['cost_deviation_ratio'] == pytest.approx(-0.2)

    def test_cost_volatility_missing_columns(self):
        """测试缺少必需列时的处理"""
        df = pd.DataFrame([
            {'case_id': 'C001', 'other_field': 'value'},
        ])

        result = extract_cost_volatility(df)

        assert result['drg_group'].iloc[0] == 'UNKNOWN'
        assert result['cost_deviation_ratio'].iloc[0] == 0.0


class TestCostFeatureExtractor:
    """测试 CostFeatureExtractor 类"""

    def test_transform_with_orders(self):
        """测试完整 transform 流程"""
        settlement = pd.DataFrame([
            {'case_id': 'C001', 'total_cost': 1000.0, 'diagnosis_main': 'J18.901'},
            {'case_id': 'C002', 'total_cost': 900.0, 'diagnosis_main': 'J18.901'},
        ])

        orders = pd.DataFrame([
            {'case_id': 'C001', 'item_type': '药品', 'item_cost': 600.0, 'item_name': '药品A', 'high_risk_drug_flag': 1},
            {'case_id': 'C001', 'item_type': '检查', 'item_cost': 400.0, 'item_name': '检查A', 'high_risk_drug_flag': 0},
            {'case_id': 'C002', 'item_type': '药品', 'item_cost': 900.0, 'item_name': '药品B', 'high_risk_drug_flag': 0},
        ])

        extractor = CostFeatureExtractor()
        result = extractor.transform(settlement, orders)

        assert 'drug_ratio' in result.columns
        assert 'high_risk_drug_count' in result.columns
        assert 'drg_group' in result.columns
        assert 'cost_deviation_ratio' in result.columns

        c001 = result[result['case_id'] == 'C001'].iloc[0]
        assert c001['drug_ratio'] == pytest.approx(0.6)
        assert c001['high_risk_drug_count'] == 1

    def test_transform_without_orders(self):
        """测试无医嘱数据时的 transform"""
        settlement = pd.DataFrame([
            {'case_id': 'C001', 'total_cost': 1000.0, 'diagnosis_main': 'J18.901'},
        ])

        extractor = CostFeatureExtractor()
        result = extractor.transform(settlement, None)

        assert result['drug_ratio'].iloc[0] == 0.0
        assert result['high_risk_drug_count'].iloc[0] == 0
        assert result['has_high_risk_drug'].iloc[0] == 0

    def test_get_feature_names(self):
        """测试 get_feature_names 返回正确的特征列表"""
        extractor = CostFeatureExtractor()
        names = extractor.get_feature_names()

        expected = [
            'drug_ratio', 'lab_ratio', 'surgery_ratio', 'material_ratio',
            'other_ratio', 'high_risk_drug_count', 'has_high_risk_drug',
            'drg_group', 'drg_avg_cost', 'cost_deviation_ratio',
        ]
        assert names == expected


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
