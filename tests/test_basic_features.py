"""
基础特征工程模块单元测试
"""

import pytest
import pandas as pd
import os
import sys

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from feature_engine import (
    extract_age_group,
    extract_diagnosis_features,
    extract_los_features,
    BasicFeatureExtractor
)


class TestExtractAgeGroup:
    """测试 extract_age_group 函数"""

    def test_children_age(self):
        """测试儿童年龄段 (0-14)"""
        assert extract_age_group(0) == '儿童'
        assert extract_age_group(5) == '儿童'
        assert extract_age_group(14) == '儿童'

    def test_youth_age(self):
        """测试青年年龄段 (15-44)"""
        assert extract_age_group(15) == '青年'
        assert extract_age_group(30) == '青年'
        assert extract_age_group(44) == '青年'

    def test_middle_age(self):
        """测试中年年龄段 (45-64)"""
        assert extract_age_group(45) == '中年'
        assert extract_age_group(55) == '中年'
        assert extract_age_group(64) == '中年'

    def test_elderly_age(self):
        """测试老年年龄段 (65+)"""
        assert extract_age_group(65) == '老年'
        assert extract_age_group(80) == '老年'
        assert extract_age_group(100) == '老年'

    def test_negative_age(self):
        """测试负数年龄"""
        assert extract_age_group(-1) == '未知'


class TestExtractDiagnosisFeatures:
    """测试 extract_diagnosis_features 函数"""

    def test_diagnosis_count(self):
        """测试诊断数量计算"""
        df = pd.DataFrame({
            'case_id': ['C001', 'C002', 'C003'],
            'diagnosis_codes': ['J18.9', 'E11.9,I10', 'J44.0,K29.5,E87.6'],
            'surgery_codes': ['', '', '']
        })
        result = extract_diagnosis_features(df)
        assert result.loc[0, 'diagnosis_count'] == 1
        assert result.loc[1, 'diagnosis_count'] == 2
        assert result.loc[2, 'diagnosis_count'] == 3

    def test_surgery_count(self):
        """测试手术数量计算"""
        df = pd.DataFrame({
            'case_id': ['C001', 'C002', 'C003'],
            'diagnosis_codes': ['', '', ''],
            'surgery_codes': ['', '78.59', '45.21,78.59,06.39']
        })
        result = extract_diagnosis_features(df)
        assert result.loc[0, 'surgery_count'] == 0
        assert result.loc[1, 'surgery_count'] == 1
        assert result.loc[2, 'surgery_count'] == 3

    def test_cc_flag_diabetes(self):
        """测试糖尿病合并症标记"""
        df = pd.DataFrame({
            'case_id': ['C001', 'C002'],
            'diagnosis_codes': ['J18.9', 'E11.9'],
            'surgery_codes': ['', '']
        })
        result = extract_diagnosis_features(df)
        assert result.loc[0, 'cc_flag'] == 0
        assert result.loc[1, 'cc_flag'] == 1

    def test_cc_flag_heart_failure(self):
        """测试心力衰竭合并症标记"""
        df = pd.DataFrame({
            'case_id': ['C001', 'C002'],
            'diagnosis_codes': ['J18.9', 'I50.9'],
            'surgery_codes': ['', '']
        })
        result = extract_diagnosis_features(df)
        assert result.loc[0, 'cc_flag'] == 0
        assert result.loc[1, 'cc_flag'] == 1

    def test_cc_flag_multiple(self):
        """测试多合并症标记"""
        df = pd.DataFrame({
            'case_id': ['C001'],
            'diagnosis_codes': ['E11.9,I50.9,N18.3'],
            'surgery_codes': ['']
        })
        result = extract_diagnosis_features(df)
        assert result.loc[0, 'cc_flag'] == 1

    def test_empty_diagnosis_codes(self):
        """测试空诊断码"""
        df = pd.DataFrame({
            'case_id': ['C001'],
            'diagnosis_codes': [''],
            'surgery_codes': ['']
        })
        result = extract_diagnosis_features(df)
        assert result.loc[0, 'diagnosis_count'] == 0
        assert result.loc[0, 'cc_flag'] == 0

    def test_nan_diagnosis_codes(self):
        """测试 NaN 诊断码"""
        df = pd.DataFrame({
            'case_id': ['C001'],
            'diagnosis_codes': [None],
            'surgery_codes': [None]
        })
        result = extract_diagnosis_features(df)
        assert result.loc[0, 'diagnosis_count'] == 0
        assert result.loc[0, 'cc_flag'] == 0


class TestExtractLosFeatures:
    """测试 extract_los_features 函数"""

    def test_los_calculation(self):
        """测试住院天数计算"""
        df = pd.DataFrame({
            'case_id': ['C001', 'C002', 'C003'],
            'admit_date': ['2024-01-01', '2024-01-01', '2024-01-01'],
            'discharge_date': ['2024-01-05', '2024-01-10', '2024-01-20']
        })
        result = extract_los_features(df)
        assert result.loc[0, 'los'] == 4
        assert result.loc[1, 'los'] == 9
        assert result.loc[2, 'los'] == 19

    def test_los_category_short(self):
        """测试短期住院分类 (<7天)"""
        df = pd.DataFrame({
            'case_id': ['C001'],
            'admit_date': ['2024-01-01'],
            'discharge_date': ['2024-01-05']
        })
        result = extract_los_features(df)
        assert result.loc[0, 'los_category'] == '短期'

    def test_los_category_medium(self):
        """测试中期住院分类 (7-14天)"""
        df = pd.DataFrame({
            'case_id': ['C001', 'C002'],
            'admit_date': ['2024-01-01', '2024-01-01'],
            'discharge_date': ['2024-01-08', '2024-01-15']
        })
        result = extract_los_features(df)
        assert result.loc[0, 'los_category'] == '中期'
        assert result.loc[1, 'los_category'] == '中期'

    def test_los_category_long(self):
        """测试长期住院分类 (>14天)"""
        df = pd.DataFrame({
            'case_id': ['C001'],
            'admit_date': ['2024-01-01'],
            'discharge_date': ['2024-01-20']
        })
        result = extract_los_features(df)
        assert result.loc[0, 'los_category'] == '长期'

    def test_los_same_day(self):
        """测试当日住院（住院天数为0）"""
        df = pd.DataFrame({
            'case_id': ['C001'],
            'admit_date': ['2024-01-01'],
            'discharge_date': ['2024-01-01']
        })
        result = extract_los_features(df)
        assert result.loc[0, 'los'] == 0
        assert result.loc[0, 'los_category'] == '短期'

    def test_missing_date_columns(self):
        """测试缺失日期列"""
        df = pd.DataFrame({
            'case_id': ['C001']
        })
        result = extract_los_features(df)
        assert result.loc[0, 'los'] == 0
        assert result.loc[0, 'los_category'] == '未知'


class TestBasicFeatureExtractor:
    """测试 BasicFeatureExtractor 类"""

    def test_transform_all_features(self):
        """测试完整特征提取"""
        df = pd.DataFrame({
            'case_id': ['C001'],
            'age': [65],
            'diagnosis_codes': ['E11.9,I50.9'],
            'surgery_codes': ['78.59'],
            'admit_date': ['2024-01-01'],
            'discharge_date': ['2024-01-10']
        })

        extractor = BasicFeatureExtractor()
        result = extractor.transform(df)

        assert 'age_group' in result.columns
        assert 'diagnosis_count' in result.columns
        assert 'surgery_count' in result.columns
        assert 'cc_flag' in result.columns
        assert 'los' in result.columns
        assert 'los_category' in result.columns

        assert result.loc[0, 'age_group'] == '老年'
        assert result.loc[0, 'diagnosis_count'] == 2
        assert result.loc[0, 'surgery_count'] == 1
        assert result.loc[0, 'cc_flag'] == 1
        assert result.loc[0, 'los'] == 9
        assert result.loc[0, 'los_category'] == '中期'

    def test_get_feature_names(self):
        """测试获取特征名称列表"""
        extractor = BasicFeatureExtractor()
        feature_names = extractor.get_feature_names()

        assert 'age_group' in feature_names
        assert 'diagnosis_count' in feature_names
        assert 'surgery_count' in feature_names
        assert 'cc_flag' in feature_names
        assert 'los' in feature_names
        assert 'los_category' in feature_names


if __name__ == '__main__':
    pytest.main([__file__, '-v'])