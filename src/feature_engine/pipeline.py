"""
特征管道模块 - 整合所有特征提取步骤为统一管道
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple, List

from .basic_features import BasicFeatureExtractor
from .cost_features import CostFeatureExtractor
from .denial_features import DenialFeatureExtractor


class FeaturePipeline:
    """
    特征工程统一管道

    整合基础特征、费用特征、拒付特征的提取流程，
    输出适合模型训练的的特征矩阵 X 和标签 y。
    """

    def __init__(
        self,
        settlement_df: pd.DataFrame,
        orders_df: Optional[pd.DataFrame] = None
    ):
        """
        初始化特征管道

        Args:
            settlement_df: 历史结算数据 DataFrame
            orders_df: 当月医嘱数据 DataFrame（可选）
        """
        self.settlement_df = settlement_df.copy()
        self.orders_df = orders_df.copy() if orders_df is not None else None
        self.feature_names_: List[str] = []
        self._fitted = False

        # 初始化各特征提取器
        self.basic_extractor = BasicFeatureExtractor()
        self.cost_extractor = CostFeatureExtractor()
        self.denial_extractor = DenialFeatureExtractor()

    def transform(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        执行完整的特征工程流程

        Returns:
            Tuple of (特征矩阵 X DataFrame, 标签 y Series)
        """
        result = self.settlement_df.copy()

        # 1. 基础特征（人口统计+诊断特征）
        result = self.basic_extractor.transform(result)

        # 2. 费用特征（从结算数据或医嘱数据聚合）
        if self.orders_df is not None and not self.orders_df.empty:
            result = self.cost_extractor.transform(result, self.orders_df)
        else:
            # 无医嘱数据时，只用结算数据提取费用特征
            result = self.cost_extractor.transform(result, None)

        # 3. 拒付特征（标签和历史特征）
        result = self.denial_extractor.transform(result)

        # 保存特征名称
        self._extract_feature_names(result)
        self._fitted = True

        # 分离特征矩阵和标签
        y = result['denial_label'] if 'denial_label' in result.columns else pd.Series(0, index=result.index)

        # 选择数值特征列作为 X
        numeric_cols = self._get_numeric_features(result)
        X = result[numeric_cols].copy()

        # 确保类别列被编码为数值
        X = self._encode_categorical(X, result)

        return X, y

    def _extract_feature_names(self, df: pd.DataFrame) -> None:
        """从各提取器收集特征名称"""
        self.feature_names_ = []

        # 基础特征
        self.feature_names_.extend(self.basic_extractor.get_feature_names())

        # 费用特征
        self.feature_names_.extend(self.cost_extractor.get_feature_names())

        # 拒付特征（排除 denial_label，这是目标变量；drg_group 是字符串，不加入数值特征）
        denial_features = self.denial_extractor.get_feature_names()
        denial_features = [f for f in denial_features if f not in ['denial_label', 'drg_group']]
        self.feature_names_.extend(denial_features)

    def _get_numeric_features(self, df: pd.DataFrame) -> List[str]:
        """获取数值型特征列"""
        numeric_features = []
        exclude_cols = [
            'case_id', 'patient_id', 'admit_date', 'discharge_date',
            'diagnosis_main', 'diagnosis_codes', 'surgery_codes',
            'settlement_result', 'age_group', 'los_category', 'drg_group',
            'denial_label'
        ]

        for col in df.columns:
            if col in exclude_cols:
                continue
            # 跳过重复列的后缀 (_x, _y)
            if col.endswith('_x') or col.endswith('_y'):
                continue
            if df[col].dtype in ['int64', 'float64', 'int32', 'float32']:
                numeric_features.append(col)
            elif col in self.feature_names_:
                # 即使不是数值型，也可能被编码
                numeric_features.append(col)

        return numeric_features

    def _encode_categorical(self, X: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        """
        将类别特征编码为数值

        Args:
            X: 特征矩阵
            df: 原始 DataFrame（包含类别列）

        Returns:
            编码后的特征矩阵
        """
        X = X.copy()

        # 编码 age_group
        if 'age_group' in df.columns and 'age_group' in X.columns:
            age_group_map = {'儿童': 0, '青年': 1, '中年': 2, '老年': 3, '未知': -1}
            X['age_group'] = df['age_group'].map(age_group_map).fillna(-1).astype(int)

        # 编码 los_category
        if 'los_category' in df.columns and 'los_category' in X.columns:
            los_map = {'短期': 0, '中期': 1, '长期': 2, '未知': -1}
            X['los_category'] = df['los_category'].map(los_map).fillna(-1).astype(int)

        return X

    def get_feature_names(self) -> List[str]:
        """
        返回所有特征名称列表

        Returns:
            特征名称列表
        """
        if not self._fitted:
            return self.feature_names_
        return self.feature_names_

    def get_feature_importance(self, model) -> pd.DataFrame:
        """
        获取特征重要性（从已训练的模型）

        Args:
            model: 已训练的模型对象（需支持 feature_importances_ 属性）

        Returns:
            包含特征名和重要性的 DataFrame，按重要性降序排列
        """
        if not hasattr(model, 'feature_importances_'):
            raise ValueError("模型对象没有 feature_importances_ 属性")

        if not self.feature_names_:
            raise ValueError("管道还未拟合，请先调用 transform()")

        importances = model.feature_importances_
        feature_names = self.get_feature_names()

        # 确保特征名称和重要性数量匹配
        if len(importances) != len(feature_names):
            # 如果不匹配，使用 generic 名称
            feature_names = [f'feature_{i}' for i in range(len(importances))]

        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False).reset_index(drop=True)

        return importance_df

    def plot_feature_importance(
        self,
        model,
        output_path: Optional[str] = None,
        top_n: int = 20
    ) -> 'plotly.graph_objects.Figure':
        """
        可视化特征重要性

        Args:
            model: 已训练的模型对象
            output_path: 输出 HTML 文件路径（可选）
            top_n: 显示前 N 个重要特征

        Returns:
            plotly 图形对象
        """
        try:
            import plotly.express as px
            import plotly.graph_objects as go
        except ImportError:
            raise ImportError("需要安装 plotly: pip install plotly")

        importance_df = self.get_feature_importance(model)
        importance_df = importance_df.head(top_n)

        fig = px.bar(
            importance_df,
            x='importance',
            y='feature',
            orientation='h',
            title='特征重要性 (Top {})'.format(top_n),
            labels={'importance': '重要性', 'feature': '特征'},
        )

        fig.update_layout(
            height=max(400, top_n * 25),
            yaxis={'categoryorder': 'total ascending'},
            template='plotly_white'
        )

        if output_path:
            fig.write_html(output_path)

        return fig


# 允许类型提示引用 plotly
from plotly.graph_objects import Figure
