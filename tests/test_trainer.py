"""trainer 模块单元测试"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import os

from src.model.trainer import train_model, save_model, load_model, get_model_params


class TestTrainModel:
    """测试 train_model 函数"""

    def test_train_model_default_params(self):
        """测试默认参数训练"""
        X = pd.DataFrame({
            "age": [25, 45, 65, 35],
            "drug_ratio": [0.3, 0.6, 0.8, 0.4],
            "los": [5, 10, 20, 7],
        })
        y = np.array([0, 1, 1, 0])

        model = train_model(X, y)

        assert model is not None
        assert hasattr(model, "predict")
        assert hasattr(model, "predict_proba")

    def test_train_model_custom_params(self):
        """测试自定义参数训练"""
        X = pd.DataFrame({
            "feature1": np.random.randn(50),
            "feature2": np.random.randn(50),
        })
        y = np.array([0, 1] * 25)

        params = {
            "n_estimators": 50,
            "max_depth": 3,
            "learning_rate": 0.05,
            "random_state": 42,
        }
        model = train_model(X, y, params=params)

        assert model.n_estimators == 50
        assert model.max_depth == 3


class TestSaveLoadModel:
    """测试模型保存和加载"""

    def test_save_and_load_model(self):
        """测试模型保存和加载后预测结果一致"""
        X = pd.DataFrame({
            "age": [25, 45, 65, 35, 55],
            "drug_ratio": [0.3, 0.6, 0.8, 0.4, 0.5],
            "los": [5, 10, 20, 7, 12],
        })
        y = np.array([0, 1, 1, 0, 1])

        model = train_model(X, y)
        original_pred = model.predict(X)
        original_proba = model.predict_proba(X)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "test_model.pkl")
            save_model(model, model_path)

            loaded_model = load_model(model_path)
            loaded_pred = loaded_model.predict(X)
            loaded_proba = loaded_model.predict_proba(X)

        np.testing.assert_array_equal(original_pred, loaded_pred)
        np.testing.assert_array_almost_equal(original_proba, loaded_proba)


class TestGetModelParams:
    """测试 get_model_params 函数"""

    def test_get_model_params(self):
        """测试获取模型参数"""
        X = pd.DataFrame({
            "feature1": np.random.randn(20),
            "feature2": np.random.randn(20),
        })
        y = np.array([0, 1] * 10)

        params = {
            "n_estimators": 80,
            "max_depth": 4,
            "random_state": 123,
        }
        model = train_model(X, y, params=params)
        model_params = get_model_params(model)

        assert model_params["n_estimators"] == 80
        assert model_params["max_depth"] == 4
        assert model_params["random_state"] == 123
