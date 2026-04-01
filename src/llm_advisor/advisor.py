"""
LLM-based denial advice generator module.

当 LLM API 可用时生成智能整改建议；不可用时降级为规则模板。
"""

import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class DenialAdvisor:
    """
    医保拒付整改建议生成器。

    支持两种模式：
    - LLM 模式：使用 OpenAI API 生成智能建议（需要 OPENAI_API_KEY 环境变量）
    - 降级模式：使用规则引擎生成模板建议（无需 API key）
    """

    def __init__(self, api_key: Optional[str] = None):
        """
        初始化 DenialAdvisor。

        Args:
            api_key: OpenAI API key。若未提供，将从环境变量 OPENAI_API_KEY 读取。
                    若环境变量也未设置，则启用降级模式。
        """
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.llm_available = self.api_key is not None and len(self.api_key) > 0
        self._client = None

        if self.llm_available:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key)
                logger.info("LLM 模式已启用，将使用 OpenAI API 生成建议")
            except ImportError:
                logger.warning("openai 包未安装，切换到降级模式")
                self.llm_available = False
        else:
            logger.info("未检测到 OPENAI_API_KEY，启用降级模式（规则引擎）")

    def generate_advice(self, case_info: dict, denial_risk: float) -> list:
        """
        为单个病例生成整改建议。

        Args:
            case_info: 病例信息字典，包含：
                - case_id: 病例ID
                - age: 年龄
                - gender: 性别
                - diagnosis_main: 主要诊断
                - los: 住院天数
                - total_cost: 总费用
                - drug_ratio: 药品费用占比
                - lab_ratio: 检查费用占比
                - surgery_ratio: 手术费用占比
                - material_ratio: 材料费用占比
                - high_risk_drug_flag: 高风险药品标记
                - cc_flag: 合并症/并发症标记
                - patient_denial_history: 患者历史拒付次数
            denial_risk: 拒付风险概率 (0-1)

        Returns:
            整改建议列表，每条建议为字符串
        """
        if self.llm_available:
            return self._llm_generate_advice(case_info, denial_risk)
        else:
            return self._rule_based_advice(case_info)

    def _llm_generate_advice(self, case_info: dict, denial_risk: float) -> list:
        """使用 LLM 生成整改建议"""
        try:
            from .prompts import (
                DENIAL_ADVICE_SYSTEM_PROMPT,
                DENIAL_ADVICE_USER_TEMPLATE,
            )

            user_prompt = DENIAL_ADVICE_USER_TEMPLATE.format(
                case_id=case_info.get("case_id", "未知"),
                age=case_info.get("age", 0),
                gender=case_info.get("gender", "未知"),
                diagnosis_main=case_info.get("diagnosis_main", "未知"),
                los=case_info.get("los", 0),
                total_cost=case_info.get("total_cost", 0),
                drug_ratio=case_info.get("drug_ratio", 0),
                lab_ratio=case_info.get("lab_ratio", 0),
                surgery_ratio=case_info.get("surgery_ratio", 0),
                material_ratio=case_info.get("material_ratio", 0),
                high_risk_drug_flag=case_info.get("high_risk_drug_flag", "无"),
                cc_flag=case_info.get("cc_flag", "无"),
                denial_risk=denial_risk,
                patient_denial_history=case_info.get("patient_denial_history", 0),
            )

            response = self._client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": DENIAL_ADVICE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
                max_tokens=500,
            )

            advice_text = response.choices[0].message.content.strip()
            # 分割成独立建议
            advices = [
                line.strip()
                for line in advice_text.split("\n")
                if line.strip() and ("建议" in line or "提醒" in line)
            ]

            if not advices:
                advices = [advice_text]

            return advices[:3]

        except Exception as e:
            logger.warning(f"LLM 调用失败，切换到降级模式: {e}")
            return self._rule_based_advice(case_info)

    def _rule_based_advice(self, case_info: dict) -> list:
        """使用规则引擎生成整改建议（降级模式）"""
        from .prompts import build_rule_based_advice
        return build_rule_based_advice(case_info)

    def batch_generate_advice(self, cases_df, denial_risks: list) -> dict:
        """
        批量生成建议。

        Args:
            cases_df: pandas DataFrame，包含多个病例的信息
            denial_risks: 与 cases_df 行对应的拒付风险概率列表

        Returns:
            字典，key 为 case_id，value 为建议列表
        """
        results = {}

        for idx, row in cases_df.iterrows():
            case_id = row.get("case_id", f"case_{idx}")
            case_info = {
                "case_id": case_id,
                "age": row.get("age", 0),
                "gender": row.get("gender", "未知"),
                "diagnosis_main": row.get("diagnosis_main", "未知"),
                "los": row.get("los", 0),
                "total_cost": row.get("total_cost", 0),
                "drug_ratio": row.get("drug_ratio", 0),
                "lab_ratio": row.get("lab_ratio", 0),
                "surgery_ratio": row.get("surgery_ratio", 0),
                "material_ratio": row.get("material_ratio", 0),
                "high_risk_drug_flag": row.get("high_risk_drug_flag", "无"),
                "cc_flag": row.get("cc_flag", "无"),
                "patient_denial_history": row.get("patient_denial_history", 0),
            }
            denial_risk = denial_risks[idx] if idx < len(denial_risks) else 0.0
            results[case_id] = self.generate_advice(case_info, denial_risk)

        return results

    def is_llm_mode(self) -> bool:
        """返回是否使用 LLM 模式"""
        return self.llm_available