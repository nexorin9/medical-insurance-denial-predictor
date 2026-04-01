"""evaluator 模块单元测试"""

import pytest
import numpy as np
import pandas as pd
import tempfile
import os

from src.model.trainer import train_model
from src.model.evaluator import (
    evaluate_model,
    plot_roc_curve,
    plot_precision_recall_curve,
    get_confusion_matrix,
)


class TestEvaluateModel:
    """测试 evaluate_model 函数"""

    def test_evaluate_model_basic(self):
        """测试基本评估指标计算"""
        X = pd.DataFrame({
            "age": [25, 45, 65, 35, 55, 30, 70, 40],
            "drug_ratio": [0.3, 0.6, 0.8, 0.4, 0.5, 0.35, 0.75, 0.45],
            "los": [5, 10, 20, 7, 12, 6, 25, 8],
        })
        y = np.array([0, 1, 1, 0, 1, 0, 1, 0])

        model = train_model(X, y)
        metrics = evaluate_model(model, X, y)

        assert "auc" in metrics
        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1" in metrics
        assert "average_precision" in metrics
        assert 0 <= metrics["auc"] <= 1
        assert 0 <= metrics["accuracy"] <= 1
        assert 0 <= metrics["precision"] <= 1
        assert 0 <= metrics["recall"] <= 1
        assert 0 <= metrics["f1"] <= 1

    def test_evaluate_model_all_zeros(self):
        """测试全部为同一标签时的评估（避免除零）"""
        X = pd.DataFrame({
            "feature1": np.random.randn(10),
            "feature2": np.random.randn(10),
        })
        y = np.zeros(10, dtype=int)

        model = train_model(X, y)
        metrics = evaluate_model(model, X, y)

        assert metrics["precision"] == 0
        assert metrics["recall"] == 0
        assert metrics["f1"] == 0


class TestPlotRocCurve:
    """测试 plot_roc_curve 函数"""

    def test_plot_roc_curve_creates_file(self):
        """测试 ROC 曲线文件生成"""
        X = pd.DataFrame({
            "age": [25, 45, 65, 35, 55],
            "drug_ratio": [0.3, 0.6, 0.8, 0.4, 0.5],
            "los": [5, 10, 20, 7, 12],
        })
        y = np.array([0, 1, 1, 0, 1])

        model = train_model(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "roc.html")
            plot_roc_curve(model, X, y, output_path)

            assert os.path.exists(output_path)
            assert os.path.getsize(output_path) > 0


class TestPlotPrecisionRecallCurve:
    """测试 plot_precision_recall_curve 函数"""

    def test_plot_pr_curve_creates_file(self):
        """测试 PR 曲线文件生成"""
        X = pd.DataFrame({
            "age": [25, 45, 65, 35, 55],
            "drug_ratio": [0.3, 0.6, 0.8, 0.4, 0.5],
            "los": [5, 10, 20, 7, 12],
        })
        y = np.array([0, 1, 1, 0, 1])

        model = train_model(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "pr.html")
            plot_precision_recall_curve(model, X, y, output_path)

            assert os.path.exists(output_path)
            assert os.path.getsize(output_path) > 0


class TestGetConfusionMatrix:
    """测试 get_confusion_matrix 函数"""

    def test_confusion_matrix_basic(self):
        """测试基本混淆矩阵计算"""
        X = pd.DataFrame({
            "age": [25, 45, 65, 35, 55, 30],
            "drug_ratio": [0.3, 0.6, 0.8, 0.4, 0.5, 0.35],
            "los": [5, 10, 20, 7, 12, 6],
        })
        y = np.array([0, 1, 1, 0, 1, 0])

        model = train_model(X, y)
        cm = get_confusion_matrix(model, X, y)

        assert "tn" in cm
        assert "fp" in cm
        assert "fn" in cm
        assert "tp" in cm
        assert "matrix" in cm
        assert isinstance(cm["matrix"], list)
        assert len(cm["matrix"]) == 2

    def test_confusion_matrix_all_same_label(self):
        """测试全部同一标签时的混淆矩阵"""
        X = pd.DataFrame({
            "feature1": np.random.randn(5),
            "feature2": np.random.randn(5),
        })
        y = np.ones(5, dtype=int)

        model = train_model(X, y)
        cm = get_confusion_matrix(model, X, y)

        assert cm["tn"] == 0
        assert cm["fp"] == 0
        assert cm["fn"] == 0
        assert cm["tp"] == 5
