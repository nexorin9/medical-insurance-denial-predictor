"""risk_scorer 模块单元测试"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import os

from src.model.trainer import train_model, save_model
from src.risk_scorer.scoring import RiskScorer


class TestRiskScorerInit:
    """测试 RiskScorer 初始化"""

    def test_load_model_from_path(self):
        """测试从模型路径加载模型"""
        X = pd.DataFrame({
            "feature1": np.random.randn(20),
            "feature2": np.random.randn(20),
        })
        y = np.array([0, 1] * 10)
        model = train_model(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "scoring_test_model.pkl")
            save_model(model, model_path)

            scorer = RiskScorer(model_path)
            assert scorer.model is not None
            assert hasattr(scorer.model, "predict_proba")


class TestAssignTier:
    """测试风险等级分配逻辑"""

    def test_high_risk_threshold(self):
        """测试高风险阈值（>=0.6）"""
        X = pd.DataFrame({
            "feature1": np.random.randn(10),
            "feature2": np.random.randn(10),
        })
        y = np.array([1] * 10)

        model = train_model(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "test_model.pkl")
            save_model(model, model_path)
            scorer = RiskScorer(model_path)

            assert scorer._assign_tier(0.6) == "高风险"
            assert scorer._assign_tier(0.7) == "高风险"
            assert scorer._assign_tier(0.99) == "高风险"

    def test_medium_risk_threshold(self):
        """测试中风险阈值（0.3-0.6）"""
        X = pd.DataFrame({
            "feature1": np.random.randn(10),
            "feature2": np.random.randn(10),
        })
        y = np.array([0, 1] * 5)

        model = train_model(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "test_model.pkl")
            save_model(model, model_path)
            scorer = RiskScorer(model_path)

            assert scorer._assign_tier(0.3) == "中风险"
            assert scorer._assign_tier(0.45) == "中风险"
            assert scorer._assign_tier(0.59) == "中风险"

    def test_low_risk_threshold(self):
        """测试低风险阈值（<0.3）"""
        X = pd.DataFrame({
            "feature1": np.random.randn(10),
            "feature2": np.random.randn(10),
        })
        y = np.array([0] * 10)

        model = train_model(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "test_model.pkl")
            save_model(model, model_path)
            scorer = RiskScorer(model_path)

            assert scorer._assign_tier(0.0) == "低风险"
            assert scorer._assign_tier(0.1) == "低风险"
            assert scorer._assign_tier(0.29) == "低风险"


class TestScoreCases:
    """测试 score_cases 方法"""

    def test_score_cases_returns_dataframe(self):
        """测试返回 DataFrame 结构"""
        X = pd.DataFrame({
            "feature1": np.random.randn(20),
            "feature2": np.random.randn(20),
        })
        y = np.array([0, 1] * 10)
        model = train_model(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "test_model.pkl")
            save_model(model, model_path)
            scorer = RiskScorer(model_path)

            result = scorer.score_cases(X)

        assert isinstance(result, pd.DataFrame)
        assert "case_id" in result.columns
        assert "probability" in result.columns
        assert "risk_tier" in result.columns

    def test_score_cases_custom_case_ids(self):
        """测试自定义病例 ID"""
        X = pd.DataFrame({
            "feature1": np.random.randn(20),
            "feature2": np.random.randn(20),
        })
        y = np.array([0, 1] * 10)
        model = train_model(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "test_model.pkl")
            save_model(model, model_path)
            scorer = RiskScorer(model_path)

            custom_ids = [f"patient_{i:03d}" for i in range(20)]
            result = scorer.score_cases(X, case_ids=custom_ids)

        assert result["case_id"].tolist() == custom_ids

    def test_score_cases_probability_range(self):
        """测试概率值在 0-1 范围内"""
        X = pd.DataFrame({
            "feature1": np.random.randn(50),
            "feature2": np.random.randn(50),
            "feature3": np.random.randn(50),
        })
        y = np.array([0, 1] * 25)
        model = train_model(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "test_model.pkl")
            save_model(model, model_path)
            scorer = RiskScorer(model_path)

            result = scorer.score_cases(X)

        assert result["probability"].between(0, 1).all()


class TestGetRiskSummary:
    """测试 get_risk_summary 方法"""

    def test_risk_summary_counts(self):
        """测试风险汇总统计"""
        X = pd.DataFrame({
            "feature1": np.random.randn(30),
            "feature2": np.random.randn(30),
        })
        y = np.array([0] * 30)
        model = train_model(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "test_model.pkl")
            save_model(model, model_path)
            scorer = RiskScorer(model_path)

            scored = scorer.score_cases(X)
            summary = scorer.get_risk_summary(scored)

        assert "高风险" in summary
        assert "中风险" in summary
        assert "低风险" in summary
        assert "总计" in summary
        assert "平均概率" in summary
        assert "最高概率" in summary
        assert summary["总计"] == 30
        assert summary["高风险"] + summary["中风险"] + summary["低风险"] == 30


class TestGetTopRiskCases:
    """测试 get_top_risk_cases 方法"""

    def test_top_risk_cases_sorted(self):
        """测试返回结果按概率降序排列"""
        X = pd.DataFrame({
            "feature1": np.random.randn(50),
            "feature2": np.random.randn(50),
        })
        y = np.array([0, 1] * 25)
        model = train_model(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "test_model.pkl")
            save_model(model, model_path)
            scorer = RiskScorer(model_path)

            scored = scorer.score_cases(X)
            top_cases = scorer.get_top_risk_cases(scored, n=10)

        assert len(top_cases) == 10
        assert top_cases["probability"].is_monotonic_decreasing

    def test_top_n_default(self):
        """测试默认返回前 20 条"""
        X = pd.DataFrame({
            "feature1": np.random.randn(100),
            "feature2": np.random.randn(100),
        })
        y = np.array([0, 1] * 50)
        model = train_model(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "test_model.pkl")
            save_model(model, model_path)
            scorer = RiskScorer(model_path)

            scored = scorer.score_cases(X)
            top_cases = scorer.get_top_risk_cases(scored)

        assert len(top_cases) == 20

    def test_top_n_less_than_total(self):
        """测试当 n 大于总数时返回全部"""
        X = pd.DataFrame({
            "feature1": np.random.randn(5),
            "feature2": np.random.randn(5),
        })
        y = np.array([0, 1, 0, 1, 0])
        model = train_model(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "test_model.pkl")
            save_model(model, model_path)
            scorer = RiskScorer(model_path)

            scored = scorer.score_cases(X)
            top_cases = scorer.get_top_risk_cases(scored, n=100)

        assert len(top_cases) == 5


class TestAddCaseDetails:
    """测试 add_case_details 方法"""

    def test_merge_details(self):
        """测试合并病例详情"""
        X = pd.DataFrame({
            "feature1": np.random.randn(10),
            "feature2": np.random.randn(10),
        })
        y = np.array([0, 1] * 5)
        model = train_model(X, y)

        details = pd.DataFrame({
            "case_id": [f"case_{i}" for i in range(10)],
            "patient_name": [f"患者{i}" for i in range(10)],
            "department": ["内科"] * 10,
        })

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "test_model.pkl")
            save_model(model, model_path)
            scorer = RiskScorer(model_path)

            scored = scorer.score_cases(X)
            merged = scorer.add_case_details(scored, details)

        assert "patient_name" in merged.columns
        assert "department" in merged.columns
        assert len(merged) == 10
