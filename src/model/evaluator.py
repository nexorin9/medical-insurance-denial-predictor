"""模型评估模块：计算 AUC、Precision、Recall、F1，绘制 ROC 和 PR 曲线"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import (
    auc,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)


def evaluate_model(model, X_test, y_test) -> dict:
    """
    计算模型评估指标：AUC、准确率、精确率、召回率、F1。

    Args:
        model: 训练好的分类模型（需有 predict_proba 方法）
        X_test: 测试特征矩阵
        y_test: 测试标签

    Returns:
        包含各项指标的字典
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)

    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_proba)
    avg_precision = average_precision_score(y_test, y_proba)

    return {
        "auc": round(roc_auc, 4),
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "average_precision": round(avg_precision, 4),
    }


def plot_roc_curve(model, X_test, y_test, output_path: str) -> None:
    """
    绘制 ROC 曲线并保存为 HTML 文件。

    Args:
        model: 训练好的分类模型
        X_test: 测试特征矩阵
        y_test: 测试标签
        output_path: 输出 HTML 文件路径
    """
    y_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"ROC (AUC = {roc_auc:.4f})",
            line=dict(color="steelblue", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random",
            line=dict(color="gray", width=1, dash="dash"),
        )
    )

    fig.update_layout(
        title="ROC 曲线",
        xaxis_title="假阳性率 (FPR)",
        yaxis_title="真阳性率 (TPR)",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        width=600,
        height=500,
        legend=dict(x=0.6, y=0.1),
    )

    fig.write_html(output_path)


def plot_precision_recall_curve(
    model, X_test, y_test, output_path: str
) -> None:
    """
    绘制 Precision-Recall 曲线并保存为 HTML 文件。

    Args:
        model: 训练好的分类模型
        X_test: 测试特征矩阵
        y_test: 测试标签
        output_path: 输出 HTML 文件路径
    """
    y_proba = model.predict_proba(X_test)[:, 1]
    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_proba)
    avg_precision = average_precision_score(y_test, y_proba)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recall_vals,
            y=precision_vals,
            mode="lines",
            name=f"PR (AP = {avg_precision:.4f})",
            line=dict(color="coral", width=2),
        )
    )

    fig.update_layout(
        title="Precision-Recall 曲线",
        xaxis_title="召回率 (Recall)",
        yaxis_title="精确率 (Precision)",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        width=600,
        height=500,
        legend=dict(x=0.6, y=0.1),
    )

    fig.write_html(output_path)


def get_confusion_matrix(model, X_test, y_test) -> dict:
    """
    计算并返回混淆矩阵。

    Args:
        model: 训练好的分类模型
        X_test: 测试特征矩阵
        y_test: 测试标签

    Returns:
        包含混淆矩阵各元素的字典
    """
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    if cm.size == 1:
        if y_test[0] == 0:
            tn, fp, fn, tp = cm[0, 0], 0, 0, 0
        else:
            tn, fp, fn, tp = 0, 0, 0, cm[0, 0]
    else:
        tn, fp, fn, tp = cm.ravel()

    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "matrix": cm.tolist(),
    }
