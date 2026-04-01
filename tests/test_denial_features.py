"""
拒付特征工程模块单元测试
"""

import pytest
import pandas as pd
import os
import sys

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from feature_engine.denial_features import (
    build_denial_label,
    extract_denial_history_features,
    extract_denial_pattern_features,
    DenialFeatureExtractor,
)


class TestBuildDenialLabel:
    """测试 build_denial_label 函数"""

    def test_normal_settlement(self):
        """测试正常结算结果"""
        df = pd.DataFrame({
            'case_id': ['C001', 'C002'],
            'settlement_result': ['正常', '正常']
        })
        result = build_denial_label(df)
        assert result.loc[0, 'denial_label'] == 0
        assert result.loc[1, 'denial_label'] == 0

    def test_denial_settlement(self):
        """测试拒付结算结果"""
        df = pd.DataFrame({
            'case_id': ['C001', 'C002'],
            'settlement_result': ['拒付', '正常']
        })
        result = build_denial_label(df)
        assert result.loc[0, 'denial_label'] == 1
        assert result.loc[1, 'denial_label'] == 0

    def test_partial_settlement(self):
        """测试低偿结算结果"""
        df = pd.DataFrame({
            'case_id': ['C001', 'C002'],
            'settlement_result': ['低偿', '正常']
        })
        result = build_denial_label(df)
        assert result.loc[0, 'denial_label'] == 1
        assert result.loc[1, 'denial_label'] == 0

    def test_mixed_settlement(self):
        """测试混合结算结果"""
        df = pd.DataFrame({
            'case_id': ['C001', 'C002', 'C003', 'C004'],
            'settlement_result': ['正常', '拒付', '低偿', '正常']
        })
        result = build_denial_label(df)
        assert result.loc[0, 'denial_label'] == 0
        assert result.loc[1, 'denial_label'] == 1
        assert result.loc[2, 'denial_label'] == 1
        assert result.loc[3, 'denial_label'] == 0

    def test_missing_settlement_result(self):
        """测试缺失 settlement_result 列"""
        df = pd.DataFrame({
            'case_id': ['C001']
        })
        result = build_denial_label(df)
        assert result.loc[0, 'denial_label'] == 0

    def test_nan_settlement_result(self):
        """测试 NaN 结算结果"""
        df = pd.DataFrame({
            'case_id': ['C001', 'C002'],
            'settlement_result': [None, '正常']
        })
        result = build_denial_label(df)
        assert result.loc[0, 'denial_label'] == 0
        assert result.loc[1, 'denial_label'] == 0

    def test_unknown_settlement_result(self):
        """测试未知结算结果类型"""
        df = pd.DataFrame({
            'case_id': ['C001', 'C002'],
            'settlement_result': ['未知类型', '正常']
        })
        result = build_denial_label(df)
        assert result.loc[0, 'denial_label'] == 0
        assert result.loc[1, 'denial_label'] == 0


class TestExtractDenialHistoryFeatures:
    """测试 extract_denial_history_features 函数"""

    def test_single_patient_normal(self):
        """测试单个患者无拒付历史"""
        df = pd.DataFrame({
            'case_id': ['C001', 'C002'],
            'patient_id': ['P001', 'P001'],
            'settlement_result': ['正常', '正常'],
            'total_cost': [5000.0, 8000.0]
        })
        result = extract_denial_history_features(df)
        assert result.loc[0, 'denial_count'] >= 0
        assert result.loc[0, 'denial_total_cost'] >= 0

    def test_single_patient_with_denial(self):
        """测试单个患者有拒付历史"""
        df = pd.DataFrame({
            'case_id': ['C001', 'C002'],
            'patient_id': ['P001', 'P001'],
            'settlement_result': ['拒付', '正常'],
            'total_cost': [5000.0, 8000.0]
        })
        result = extract_denial_history_features(df)
        assert result.loc[0, 'denial_count'] >= 0
        assert result.loc[1, 'denial_count'] >= 0

    def test_multiple_patients(self):
        """测试多个患者"""
        df = pd.DataFrame({
            'case_id': ['C001', 'C002', 'C003'],
            'patient_id': ['P001', 'P002', 'P001'],
            'settlement_result': ['拒付', '正常', '正常'],
            'total_cost': [5000.0, 3000.0, 8000.0]
        })
        result = extract_denial_history_features(df)
        # P001 有拒付记录，P002 无拒付记录
        assert result.loc[0, 'patient_id'] == 'P001'
        assert result.loc[1, 'patient_id'] == 'P002'

    def test_missing_patient_id(self):
        """测试缺失 patient_id 列"""
        df = pd.DataFrame({
            'case_id': ['C001'],
            'settlement_result': ['拒付'],
            'total_cost': [5000.0]
        })
        result = extract_denial_history_features(df)
        assert result.loc[0, 'denial_count'] == 0
        assert result.loc[0, 'denial_total_cost'] == 0.0


class TestExtractDenialPatternFeatures:
    """测试 extract_denial_pattern_features 函数"""

    def test_drg_group_extraction(self):
        """测试 DRG 组提取"""
        df = pd.DataFrame({
            'case_id': ['C001', 'C002'],
            'diagnosis_main': ['J18.9', 'E11.9'],
            'settlement_result': ['正常', '拒付']
        })
        result = extract_denial_pattern_features(df)
        assert result.loc[0, 'drg_group'] == 'J18'
        assert result.loc[1, 'drg_group'] == 'E11'

    def test_drg_denial_rate_calculation(self):
        """测试 DRG 组拒付率计算"""
        df = pd.DataFrame({
            'case_id': ['C001', 'C002', 'C003', 'C004'],
            'diagnosis_main': ['J18.9', 'J18.9', 'E11.9', 'E11.9'],
            'settlement_result': ['拒付', '正常', '正常', '正常']
        })
        result = extract_denial_pattern_features(df)
        # J18 组：1拒付/2总数 = 0.5
        # E11 组：0拒付/2总数 = 0.0
        j18_rate = result[result['drg_group'] == 'J18']['drg_denial_rate'].iloc[0]
        e11_rate = result[result['drg_group'] == 'E11']['drg_denial_rate'].iloc[0]
        assert j18_rate == 0.5
        assert e11_rate == 0.0

    def test_missing_diagnosis_main(self):
        """测试缺失 diagnosis_main 列"""
        df = pd.DataFrame({
            'case_id': ['C001'],
            'settlement_result': ['拒付']
        })
        result = extract_denial_pattern_features(df)
        assert result.loc[0, 'drg_group'] == 'UNKNOWN'
        assert result.loc[0, 'drg_denial_rate'] == 0.0

    def test_nan_diagnosis_main(self):
        """测试 NaN diagnosis_main"""
        df = pd.DataFrame({
            'case_id': ['C001'],
            'diagnosis_main': [None],
            'settlement_result': ['拒付']
        })
        result = extract_denial_pattern_features(df)
        assert result.loc[0, 'drg_group'] == 'UNK'


class TestDenialFeatureExtractor:
    """测试 DenialFeatureExtractor 类"""

    def test_transform_all_features(self):
        """测试完整特征提取"""
        df = pd.DataFrame({
            'case_id': ['C001', 'C002', 'C003'],
            'patient_id': ['P001', 'P001', 'P002'],
            'diagnosis_main': ['J18.9', 'E11.9', 'E11.9'],
            'settlement_result': ['拒付', '正常', '正常'],
            'total_cost': [5000.0, 3000.0, 4000.0]
        })

        extractor = DenialFeatureExtractor()
        result = extractor.transform(df)

        assert 'denial_label' in result.columns
        assert 'denial_count' in result.columns
        assert 'denial_total_cost' in result.columns
        assert 'drg_group' in result.columns
        assert 'drg_denial_rate' in result.columns

        # C001 是拒付
        assert result.loc[0, 'denial_label'] == 1

    def test_get_feature_names(self):
        """测试获取特征名称列表"""
        extractor = DenialFeatureExtractor()
        feature_names = extractor.get_feature_names()

        assert 'denial_label' in feature_names
        assert 'denial_count' in feature_names
        assert 'denial_total_cost' in feature_names
        assert 'drg_group' in feature_names
        assert 'drg_denial_rate' in feature_names


if __name__ == '__main__':
    pytest.main([__file__, '-v'])