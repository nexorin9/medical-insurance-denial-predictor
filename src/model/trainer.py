"""LightGBM 模型训练与保存模块"""

import joblib
import lightgbm as lgb
from pathlib import Path
from typing import Optional, Dict, Any


def train_model(
    X,
    y,
    params: Optional[Dict[str, Any]] = None
) -> lgb.LGBMClassifier:
    """
    训练 LightGBM 二分类模型预测拒付概率。

    Args:
        X: 特征矩阵 (pandas.DataFrame 或 numpy.ndarray)
        y: 标签向量 (0=正常, 1=拒付或低偿)
        params: 模型参数字典，若为 None 则使用默认参数

    Returns:
        训练好的 LightGBMClassifier 模型
    """
    if params is None:
        params = {
            "n_estimators": 100,
            "max_depth": 5,
            "learning_rate": 0.1,
            "scale_pos_weight": 3,  # 拒付样本少，需要加权
            "random_state": 42,
            "verbose": -1,
        }

    model = lgb.LGBMClassifier(**params)
    model.fit(X, y)
    return model


def save_model(model: lgb.LGBMClassifier, path: str) -> None:
    """
    使用 joblib 保存模型到指定路径。

    Args:
        model: 训练好的模型
        path: 保存路径（如 models/denial_model.pkl）
    """
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str) -> lgb.LGBMClassifier:
    """
    从指定路径加载模型。

    Args:
        path: 模型文件路径

    Returns:
        加载的 LightGBMClassifier 模型
    """
    return joblib.load(path)


def get_model_params(model: lgb.LGBMClassifier) -> Dict[str, Any]:
    """
    返回当前模型参数供调试使用。

    Args:
        model: 训练好的模型

    Returns:
        包含模型参数的字典
    """
    return model.get_params()
