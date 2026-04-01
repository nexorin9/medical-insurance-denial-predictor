"""报告生成模块 - 生成 HTML 和 Excel 格式的风险报告"""

from .html_report import generate_html_report
from .excel_export import generate_excel_export

__all__ = ['generate_html_report', 'generate_excel_export']