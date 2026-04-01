"""
报告生成模块单元测试
"""

import os
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.report_generator import generate_html_report, generate_excel_export


class TestHTMLReport:
    """HTML 报告生成测试"""

    def test_generate_html_report_basic(self):
        """测试基本的 HTML 报告生成"""
        # 准备测试数据
        scored_cases = pd.DataFrame({
            'case_id': [f'case_{i}' for i in range(1, 11)],
            'probability': [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05],
            'risk_tier': ['高风险', '高风险', '高风险', '中风险', '中风险',
                          '中风险', '低风险', '低风险', '低风险', '低风险']
        })

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'test_report.html')
            result = generate_html_report(scored_cases, output_path)

            # 验证文件生成
            assert os.path.exists(result)
            assert result == output_path

            # 验证文件内容
            with open(result, 'r', encoding='utf-8') as f:
                content = f.read()
                assert '医保拒付风险预测报告' in content
                assert '高风险' in content
                assert 'case_1' in content

    def test_generate_html_report_with_details(self):
        """测试带详情的 HTML 报告生成"""
        scored_cases = pd.DataFrame({
            'case_id': ['case_1', 'case_2', 'case_3'],
            'probability': [0.8, 0.5, 0.2],
            'risk_tier': ['高风险', '中风险', '低风险']
        })

        case_details = pd.DataFrame({
            'case_id': ['case_1', 'case_2', 'case_3'],
            'diagnosis_main': ['肺炎', '糖尿病', '感冒'],
            'los': [7, 5, 3],
            'total_cost': [15000, 8000, 3000],
            'drug_ratio': [0.6, 0.4, 0.3],
            'high_risk_drug_flag': ['有', '无', '无']
        })

        advice_dict = {
            'case_1': ['建议减少高风险药品使用', '请核对诊断依据'],
            'case_2': ['注意费用结构'],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'test_report_details.html')
            result = generate_html_report(
                scored_cases,
                output_path,
                case_details=case_details,
                advice_dict=advice_dict
            )

            assert os.path.exists(result)
            with open(result, 'r', encoding='utf-8') as f:
                content = f.read()
                assert '肺炎' in content
                assert 'case_1' in content

    def test_generate_html_report_empty(self):
        """测试空数据的报告生成"""
        scored_cases = pd.DataFrame({
            'case_id': [],
            'probability': [],
            'risk_tier': []
        })

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'empty_report.html')
            result = generate_html_report(scored_cases, output_path)

            assert os.path.exists(result)
            with open(result, 'r', encoding='utf-8') as f:
                content = f.read()
                assert '0' in content  # 总数应为 0

    def test_generate_html_report_missing_column(self):
        """测试缺少必需列时的错误处理"""
        scored_cases = pd.DataFrame({
            'case_id': ['case_1'],
            'probability': [0.5]
            # 缺少 risk_tier 列
        })

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'test_report.html')
            with pytest.raises(ValueError) as excinfo:
                generate_html_report(scored_cases, output_path)
            assert 'risk_tier' in str(excinfo.value)

    def test_generate_html_report_custom_title(self):
        """测试自定义标题"""
        scored_cases = pd.DataFrame({
            'case_id': ['case_1'],
            'probability': [0.5],
            'risk_tier': ['中风险']
        })

        custom_title = "自定义测试报告"

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'test_report.html')
            result = generate_html_report(scored_cases, output_path, title=custom_title)

            with open(result, 'r', encoding='utf-8') as f:
                content = f.read()
                assert custom_title in content


class TestExcelExport:
    """Excel 导出测试"""

    def test_generate_excel_export_basic(self):
        """测试基本的 Excel 导出"""
        scored_cases = pd.DataFrame({
            'case_id': [f'case_{i}' for i in range(1, 6)],
            'probability': [0.8, 0.6, 0.5, 0.3, 0.1],
            'risk_tier': ['高风险', '高风险', '中风险', '中风险', '低风险']
        })

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'test_export.xlsx')
            result = generate_excel_export(scored_cases, output_path)

            assert os.path.exists(result)
            assert result == output_path

            # 读取并验证 Excel 内容
            high_risk_sheet = pd.read_excel(result, sheet_name='高风险病例')
            assert len(high_risk_sheet) == 2  # 2 个高风险病例

            all_sheet = pd.read_excel(result, sheet_name='全部病例')
            assert len(all_sheet) == 5

    def test_generate_excel_export_with_details(self):
        """测试带详情的 Excel 导出"""
        scored_cases = pd.DataFrame({
            'case_id': ['case_1', 'case_2'],
            'probability': [0.8, 0.3],
            'risk_tier': ['高风险', '低风险']
        })

        case_details = pd.DataFrame({
            'case_id': ['case_1', 'case_2'],
            'diagnosis_main': ['肺炎', '感冒'],
            'total_cost': [15000, 3000]
        })

        advice_dict = {
            'case_1': ['建议减少药品使用', '请核对诊断'],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'test_export_details.xlsx')
            result = generate_excel_export(
                scored_cases,
                output_path,
                case_details=case_details,
                advice_dict=advice_dict
            )

            assert os.path.exists(result)

            # 验证建议列
            high_risk = pd.read_excel(result, sheet_name='高风险病例')
            assert '整改建议' in high_risk.columns
            assert '建议减少药品使用' in high_risk['整改建议'].iloc[0]

    def test_generate_excel_export_without_summary(self):
        """测试不包含摘要的导出"""
        scored_cases = pd.DataFrame({
            'case_id': ['case_1'],
            'probability': [0.5],
            'risk_tier': ['中风险']
        })

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'test_export.xlsx')
            generate_excel_export(scored_cases, output_path, include_summary=False)

            # 读取 Excel 文件验证工作表
            xl = pd.ExcelFile(output_path)
            assert '高风险病例' in xl.sheet_names
            assert '全部病例' in xl.sheet_names
            assert '统计摘要' not in xl.sheet_names

    def test_generate_excel_export_missing_column(self):
        """测试缺少必需列时的错误处理"""
        scored_cases = pd.DataFrame({
            'case_id': ['case_1'],
            'probability': [0.5]
            # 缺少 risk_tier 列
        })

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'test_export.xlsx')
            with pytest.raises(ValueError) as excinfo:
                generate_excel_export(scored_cases, output_path)
            assert 'risk_tier' in str(excinfo.value)


class TestReportIntegration:
    """报告生成集成测试"""

    def test_html_and_excel_together(self):
        """测试同时生成 HTML 和 Excel"""
        scored_cases = pd.DataFrame({
            'case_id': [f'case_{i}' for i in range(1, 21)],
            'probability': [0.9 - i*0.03 for i in range(20)],
            'risk_tier': (
                ['高风险'] * 8 +
                ['中风险'] * 7 +
                ['低风险'] * 5
            )
        })

        case_details = pd.DataFrame({
            'case_id': [f'case_{i}' for i in range(1, 21)],
            'diagnosis_main': ['肺炎'] * 20,
            'los': [7] * 20,
            'total_cost': [10000] * 20,
            'drug_ratio': [0.5] * 20
        })

        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = os.path.join(tmpdir, 'report.html')
            excel_path = os.path.join(tmpdir, 'report.xlsx')

            # 生成两份报告
            generate_html_report(
                scored_cases,
                html_path,
                case_details=case_details
            )

            generate_excel_export(
                scored_cases,
                excel_path,
                case_details=case_details
            )

            # 验证两份报告都生成
            assert os.path.exists(html_path)
            assert os.path.exists(excel_path)

            # 验证 Excel 内容
            high_risk = pd.read_excel(excel_path, sheet_name='高风险病例')
            assert len(high_risk) == 8