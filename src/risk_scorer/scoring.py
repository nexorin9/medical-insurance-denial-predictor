"""风险分层模块 - 对病例按拒付概率进行风险分层"""

import pandas as pd
import numpy as np
from typing import List, Optional, Tuple

from ..model.trainer import load_model


class RiskScorer:
    """
    病例风险分层器

    基于 LightGBM 模型输出的拒付概率，对病例进行风险分层，
    输出高/中/低风险等级和排序后的风险清单。
    """

    def __init__(self, model_path: str):
        """
        初始化风险分层器

        Args:
            model_path: 模型文件路径（如 models/denial_model.pkl）
        """
        self.model = load_model(model_path)
        self.model_path = model_path

    def score_cases(
        self,
        X: pd.DataFrame,
        case_ids: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        对病例进行风险评分

        Args:
            X: 特征矩阵 DataFrame
            case_ids: 病例 ID 列表（可选，默认使用 X 的索引）

        Returns:
            包含 case_id、probability、risk_tier 的 DataFrame
        """
        if case_ids is None:
            case_ids = [f"case_{i}" for i in X.index]

        # 预测概率（取拒付为正类的概率）
        proba = self.model.predict_proba(X)[:, 1]

        # 构建结果 DataFrame
        result = pd.DataFrame({
            'case_id': case_ids,
            'probability': proba
        })

        # 分配风险等级
        result['risk_tier'] = result['probability'].apply(self._assign_tier)

        return result

    def _assign_tier(self, probability: float) -> str:
        """
        根据概率分配风险等级

        Args:
            probability: 拒付概率 (0-1)

        Returns:
            风险等级字符串：高风险/中风险/低风险
        """
        if probability >= 0.6:
            return '高风险'
        elif probability >= 0.3:
            return '中风险'
        else:
            return '低风险'

    def get_risk_summary(self, scored_df: pd.DataFrame) -> dict:
        """
        获取风险分层汇总统计

        Args:
            scored_df: score_cases() 返回的 DataFrame

        Returns:
            包含各风险等级病例数量的字典
        """
        tier_counts = scored_df['risk_tier'].value_counts()

        summary = {
            '高风险': int(tier_counts.get('高风险', 0)),
            '中风险': int(tier_counts.get('中风险', 0)),
            '低风险': int(tier_counts.get('低风险', 0)),
            '总计': int(len(scored_df)),
            '平均概率': float(scored_df['probability'].mean()),
            '最高概率': float(scored_df['probability'].max()),
        }

        return summary

    def get_top_risk_cases(
        self,
        scored_df: pd.DataFrame,
        n: int = 20
    ) -> pd.DataFrame:
        """
        获取风险最高的 N 个病例

        Args:
            scored_df: score_cases() 返回的 DataFrame
            n: 返回前 N 个（默认 20）

        Returns:
            按概率降序排列的前 N 个病例 DataFrame
        """
        sorted_df = scored_df.sort_values('probability', ascending=False)
        return sorted_df.head(n).reset_index(drop=True)

    def add_case_details(
        self,
        scored_df: pd.DataFrame,
        details_df: pd.DataFrame,
        id_col: str = 'case_id'
    ) -> pd.DataFrame:
        """
        将原始病例详情合并到风险评分结果中

        Args:
            scored_df: score_cases() 返回的 DataFrame
            details_df: 包含病例原始信息的 DataFrame（需含 case_id 列）
            id_col: details_df 中病例 ID 列名

        Returns:
            合并后的 DataFrame
        """
        merged = scored_df.merge(
            details_df,
            left_on='case_id',
            right_on=id_col,
            how='left'
        )
        return merged
