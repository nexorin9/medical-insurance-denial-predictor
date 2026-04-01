"""
特征管道模块集成测试
"""

import pytest
import pandas as pd
import numpy as np
import os
import sys

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from feature_engine import FeaturePipeline


class TestFeaturePipeline:
    """测试 FeaturePipeline 类"""

    @pytest.fixture
    def sample_settlement_data(self):
        """生成示例结算数据"""
        return pd.DataFrame({
            'case_id': ['C001', 'C002', 'C003', 'C004', 'C005'],
            'patient_id': ['P001', 'P002', 'P003', 'P001', 'P005'],
            'age': [65, 35, 50, 72, 28],
            'gender': ['M', 'F', 'M', 'F', 'M'],
            'admit_date': ['2024-01-01', '2024-01-05', '2024-01-10', '2024-01-15', '2024-01-20'],
            'discharge_date': ['2024-01-10', '2024-01-12', '2024-01-25', '2024-01-30', '2024-01-22'],
            'diagnosis_main': ['E11.9', 'I50.9', 'J18.9', 'E11.9', 'K29.5'],
            'diagnosis_codes': ['E11.9,I10', 'I50.9', 'J18.9', 'E11.9,N18.3', 'K29.5,E87.6'],
            'surgery_codes': ['78.59', '', '45.21', '78.59,06.39', ''],
            'total_cost': [15000, 8000, 25000, 18000, 12000],
            'drug_ratio': [0.6, 0.3, 0.5, 0.65, 0.4],
            'lab_ratio': [0.2, 0.3, 0.2, 0.15, 0.3],
            'settlement_result': ['拒付', '正常', '低偿', '拒付', '正常'],
        })

    @pytest.fixture
    def sample_orders_data(self):
        """生成示例医嘱数据"""
        return pd.DataFrame({
            'case_id': ['C001', 'C001', 'C002', 'C003', 'C004'],
            'order_date': ['2024-01-05', '2024-01-06', '2024-01-06', '2024-01-12', '2024-01-16'],
            'item_type': ['药品', '药品', '检查', '药品', '药品'],
            'item_name': ['胰岛素注射液', '阿莫西林胶囊', '血常规', '抗生素', '胸腺五肽'],
            'item_cost': [500, 200, 150, 800, 600],
            'high_risk_drug_flag': [0, 1, 0, 1, 1],
        })

    def test_pipeline_init(self, sample_settlement_data):
        """测试管道初始化"""
        pipeline = FeaturePipeline(sample_settlement_data)

        assert pipeline.settlement_df is not None
        assert pipeline.orders_df is None
        assert pipeline._fitted is False

    def test_pipeline_init_with_orders(self, sample_settlement_data, sample_orders_data):
        """测试管道初始化（带医嘱数据）"""
        pipeline = FeaturePipeline(sample_settlement_data, sample_orders_data)

        assert pipeline.settlement_df is not None
        assert pipeline.orders_df is not None

    def test_transform_returns_xy(self, sample_settlement_data):
        """测试 transform 返回特征矩阵 X 和标签 y"""
        pipeline = FeaturePipeline(sample_settlement_data)
        X, y = pipeline.transform()

        # 检查返回类型
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)

        # 检查维度匹配
        assert len(X) == len(y)
        assert len(X) == len(sample_settlement_data)

        # 检查标签值（拒付=1, 低偿=1, 正常=0）
        assert set(y.unique()).issubset({0, 1})
        assert y.iloc[0] == 1  # C001 拒付
        assert y.iloc[1] == 0  # C002 正常
        assert y.iloc[2] == 1  # C003 低偿
        assert y.iloc[3] == 1  # C004 拒付
        assert y.iloc[4] == 0  # C005 正常

    def test_transform_with_orders(self, sample_settlement_data, sample_orders_data):
        """测试带医嘱数据的 transform"""
        pipeline = FeaturePipeline(sample_settlement_data, sample_orders_data)
        X, y = pipeline.transform()

        assert isinstance(X, pd.DataFrame)
        assert len(X) == len(y)

    def test_get_feature_names(self, sample_settlement_data):
        """测试获取特征名称"""
        pipeline = FeaturePipeline(sample_settlement_data)
        X, y = pipeline.transform()

        feature_names = pipeline.get_feature_names()
        assert isinstance(feature_names, list)
        assert len(feature_names) > 0

        # 检查特征名称包含预期的特征
        expected_features = ['age_group', 'diagnosis_count', 'surgery_count', 'cc_flag',
                             'los', 'drug_ratio', 'lab_ratio', 'denial_count', 'drg_denial_rate']
        for feat in expected_features:
            assert feat in feature_names, f"特征 {feat} 未在特征列表中"

    def test_feature_importance_with_mock_model(self, sample_settlement_data):
        """测试特征重要性提取（使用模拟模型）"""
        pipeline = FeaturePipeline(sample_settlement_data)
        X, y = pipeline.transform()

        # 创建一个简单的模拟模型类
        class MockModel:
            def __init__(self, n_features):
                self.feature_importances_ = np.random.rand(n_features)
                self.feature_importances_ = self.feature_importances_ / self.feature_importances_.sum()

        mock_model = MockModel(len(X.columns))
        importance_df = pipeline.get_feature_importance(mock_model)

        assert isinstance(importance_df, pd.DataFrame)
        assert 'feature' in importance_df.columns
        assert 'importance' in importance_df.columns
        assert len(importance_df) == len(X.columns)
        assert importance_df['importance'].is_monotonic_decreasing

    def test_pipeline_with_empty_orders(self, sample_settlement_data):
        """测试空医嘱数据的处理"""
        pipeline = FeaturePipeline(sample_settlement_data, pd.DataFrame())
        X, y = pipeline.transform()

        assert isinstance(X, pd.DataFrame)
        assert len(X) == len(sample_settlement_data)

    def test_pipeline_with_none_orders(self, sample_settlement_data):
        """测试 None 医嘱数据的处理"""
        pipeline = FeaturePipeline(sample_settlement_data, None)
        X, y = pipeline.transform()

        assert isinstance(X, pd.DataFrame)
        assert len(X) == len(sample_settlement_data)

    def test_pipeline_numeric_features_only(self, sample_settlement_data):
        """测试特征矩阵只包含数值型特征"""
        pipeline = FeaturePipeline(sample_settlement_data)
        X, y = pipeline.transform()

        # 检查所有列都是数值类型
        for col in X.columns:
            assert np.issubdtype(X[col].dtype, np.number), f"列 {col} 不是数值类型"

    def test_pipeline_fitted_flag(self, sample_settlement_data):
        """测试管道拟合标志"""
        pipeline = FeaturePipeline(sample_settlement_data)

        assert pipeline._fitted is False
        pipeline.transform()
        assert pipeline._fitted is True

    def test_feature_names_before_fit(self, sample_settlement_data):
        """测试拟合前获取特征名称"""
        pipeline = FeaturePipeline(sample_settlement_data)

        # 拟合前返回空列表或已知的特征名
        feature_names = pipeline.get_feature_names()
        assert isinstance(feature_names, list)


class TestFeaturePipelineIntegration:
    """测试特征管道的端到端集成"""

    def test_full_pipeline_with_known_data(self):
        """使用已知数据测试完整管道"""
        # 构造一个完整的测试场景
        settlement = pd.DataFrame({
            'case_id': ['C001', 'C002', 'C003'],
            'patient_id': ['P001', 'P002', 'P001'],
            'age': [70, 45, 60],
            'gender': ['M', 'F', 'M'],
            'admit_date': ['2024-01-01', '2024-01-10', '2024-01-15'],
            'discharge_date': ['2024-01-15', '2024-01-20', '2024-01-30'],
            'diagnosis_main': ['E11.9', 'I50.9', 'J18.9'],
            'diagnosis_codes': ['E11.9,I10', 'I50.9', 'J18.9,K29.5'],
            'surgery_codes': ['78.59', '', '45.21'],
            'total_cost': [20000, 10000, 30000],
            'drug_ratio': [0.7, 0.3, 0.5],
            'lab_ratio': [0.1, 0.4, 0.2],
            'settlement_result': ['拒付', '正常', '拒付'],
        })

        orders = pd.DataFrame({
            'case_id': ['C001', 'C002', 'C003'],
            'item_type': ['药品', '检查', '药品'],
            'item_cost': [1000, 500, 2000],
            'high_risk_drug_flag': [1, 0, 1],
        })

        pipeline = FeaturePipeline(settlement, orders)
        X, y = pipeline.transform()

        # 验证
        assert len(X) == 3
        assert len(y) == 3
        assert y.iloc[0] == 1  # 拒付
        assert y.iloc[1] == 0  # 正常
        assert y.iloc[2] == 1  # 拒付

        # 验证特征数量合理
        assert len(X.columns) >= 10  # 应该有足够的特征


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
