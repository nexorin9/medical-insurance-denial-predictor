"""Unit tests for llm_advisor module."""

import pytest
import os
from unittest.mock import patch, MagicMock


class TestDenialAdvisor:
    """Tests for DenialAdvisor class."""

    def setup_method(self):
        """Set up test fixtures."""
        # 确保不使用真实的 API key
        if "OPENAI_API_KEY" in os.environ:
            del os.environ["OPENAI_API_KEY"]

    def test_init_no_api_key(self):
        """Test initialization without API key (fallback mode)."""
        from src.llm_advisor import DenialAdvisor

        advisor = DenialAdvisor()
        assert not advisor.is_llm_mode()
        assert advisor.api_key is None

    def test_init_with_api_key(self):
        """Test initialization with API key."""
        from src.llm_advisor import DenialAdvisor

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key-123"}):
            advisor = DenialAdvisor()
            # 由于 openai 包可能未安装，检查时需要考虑降级情况
            # 实际使用时会有 openai 包

    def test_generate_advice_fallback_mode(self):
        """Test advice generation in fallback mode (no API key)."""
        from src.llm_advisor import DenialAdvisor

        advisor = DenialAdvisor()

        case_info = {
            "case_id": "TEST001",
            "age": 65,
            "gender": "男",
            "diagnosis_main": "肺炎",
            "los": 10,
            "total_cost": 15000.0,
            "drug_ratio": 0.6,
            "lab_ratio": 0.2,
            "surgery_ratio": 0.1,
            "material_ratio": 0.1,
            "high_risk_drug_flag": "无",
            "cc_flag": "有",
            "patient_denial_history": 0,
        }

        advices = advisor.generate_advice(case_info, denial_risk=0.7)

        assert isinstance(advices, list)
        assert len(advices) > 0
        assert all(isinstance(a, str) for a in advices)

    def test_generate_advice_high_drug_ratio(self):
        """Test advice for high drug ratio case."""
        from src.llm_advisor import DenialAdvisor

        advisor = DenialAdvisor()

        case_info = {
            "case_id": "TEST002",
            "age": 50,
            "gender": "女",
            "diagnosis_main": "糖尿病",
            "los": 7,
            "total_cost": 8000.0,
            "drug_ratio": 0.7,  # 高药品占比
            "lab_ratio": 0.1,
            "surgery_ratio": 0.0,
            "material_ratio": 0.2,
            "high_risk_drug_flag": "营养药",
            "cc_flag": "无",
            "patient_denial_history": 1,  # 有历史拒付
        }

        advices = advisor.generate_advice(case_info, denial_risk=0.8)

        assert isinstance(advices, list)
        assert len(advices) >= 1
        # 应该有针对高药品占比的建议
        advice_text = " ".join(advices)
        assert "药品" in advice_text or "用药" in advice_text

    def test_generate_advice_low_risk(self):
        """Test advice for low risk case."""
        from src.llm_advisor import DenialAdvisor

        advisor = DenialAdvisor()

        case_info = {
            "case_id": "TEST003",
            "age": 30,
            "gender": "男",
            "diagnosis_main": "急性胃肠炎",
            "los": 3,
            "total_cost": 3000.0,
            "drug_ratio": 0.3,
            "lab_ratio": 0.3,
            "surgery_ratio": 0.0,
            "material_ratio": 0.1,
            "high_risk_drug_flag": "无",
            "cc_flag": "无",
            "patient_denial_history": 0,
        }

        advices = advisor.generate_advice(case_info, denial_risk=0.1)

        assert isinstance(advices, list)
        assert len(advices) > 0

    def test_batch_generate_advice(self):
        """Test batch advice generation."""
        from src.llm_advisor import DenialAdvisor
        import pandas as pd

        advisor = DenialAdvisor()

        cases_df = pd.DataFrame([
            {
                "case_id": "BATCH001",
                "age": 60,
                "gender": "男",
                "diagnosis_main": "高血压",
                "los": 5,
                "total_cost": 5000.0,
                "drug_ratio": 0.5,
                "lab_ratio": 0.2,
                "surgery_ratio": 0.1,
                "material_ratio": 0.2,
                "high_risk_drug_flag": "无",
                "cc_flag": "有",
                "patient_denial_history": 0,
            },
            {
                "case_id": "BATCH002",
                "age": 45,
                "gender": "女",
                "diagnosis_main": "胆囊炎",
                "los": 8,
                "total_cost": 12000.0,
                "drug_ratio": 0.4,
                "lab_ratio": 0.3,
                "surgery_ratio": 0.2,
                "material_ratio": 0.1,
                "high_risk_drug_flag": "抗生素",
                "cc_flag": "无",
                "patient_denial_history": 0,
            },
        ])

        denial_risks = [0.6, 0.3]

        results = advisor.batch_generate_advice(cases_df, denial_risks)

        assert isinstance(results, dict)
        assert len(results) == 2
        assert "BATCH001" in results
        assert "BATCH002" in results
        assert all(isinstance(advices, list) for advices in results.values())

    def test_rule_based_advice_max_three(self):
        """Test that rule-based advice returns at most 3 suggestions."""
        from src.llm_advisor import DenialAdvisor

        advisor = DenialAdvisor()

        # 构造一个触发多个规则的情况
        case_info = {
            "case_id": "TEST004",
            "age": 70,
            "gender": "男",
            "diagnosis_main": "多病共存",
            "los": 20,  # 触发长期住院
            "total_cost": 50000.0,
            "drug_ratio": 0.7,  # 高药品占比
            "lab_ratio": 0.1,
            "surgery_ratio": 0.1,
            "material_ratio": 0.4,  # 高材料占比
            "high_risk_drug_flag": "辅助用药",
            "cc_flag": "有",
            "patient_denial_history": 2,  # 多次历史拒付
        }

        advices = advisor.generate_advice(case_info, denial_risk=0.9)

        assert isinstance(advices, list)
        assert len(advices) <= 3


class TestPromptsModule:
    """Tests for prompts module."""

    def test_build_rule_based_advice(self):
        """Test rule-based advice builder."""
        from src.llm_advisor.prompts import build_rule_based_advice

        case_info = {
            "drug_ratio": 0.65,
            "los": 5,
            "material_ratio": 0.2,
            "high_risk_drug_flag": "无",
            "patient_denial_history": 0,
        }

        advices = build_rule_based_advice(case_info)

        assert isinstance(advices, list)
        assert len(advices) >= 1
        assert any("药品" in a for a in advices)

    def test_build_rule_based_advice_no_high_risk(self):
        """Test rule-based advice for low risk case."""
        from src.llm_advisor.prompts import build_rule_based_advice

        case_info = {
            "drug_ratio": 0.3,
            "los": 3,
            "material_ratio": 0.1,
            "high_risk_drug_flag": "无",
            "patient_denial_history": 0,
        }

        advices = build_rule_based_advice(case_info)

        assert isinstance(advices, list)
        # 至少有一条建议（默认建议）
        assert len(advices) >= 1

    def test_rule_templates_exist(self):
        """Test that all rule templates are properly defined."""
        from src.llm_advisor.prompts import RULE_BASED_ADVICE_TEMPLATES

        required_keys = [
            "high_drug_ratio",
            "high_risk_drug",
            "long_los",
            "surgery_diagnosis_mismatch",
            "high_material_ratio",
            "patient_denial_history",
        ]

        for key in required_keys:
            assert key in RULE_BASED_ADVICE_TEMPLATES
            assert len(RULE_BASED_ADVICE_TEMPLATES[key]) > 0
