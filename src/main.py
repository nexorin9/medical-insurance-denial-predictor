"""
医保拒付预测警报器 - CLI 主入口

支持完整流程（训练+预测+报告）、仅训练、仅预测三种模式。
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from datetime import datetime

import pandas as pd

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def run_pipeline(
    history_path: str,
    orders_path: str,
    model_path: str,
    output_dir: str,
    report_name: str = "auto"
) -> dict:
    """
    执行完整的预测 pipeline

    Args:
        history_path: 历史结算数据路径
        orders_path: 当月医嘱数据路径
        model_path: 模型保存/加载路径
        output_dir: 输出目录
        report_name: 报告文件名（不含扩展名）

    Returns:
        包含执行结果的字典
    """
    start_time = time.time()
    results = {
        "status": "success",
        "cases_processed": 0,
        "training_time": 0,
        "prediction_time": 0,
        "report_time": 0,
        "error": None
    }

    # 确保输出目录存在
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 确保模型目录存在
    model_path_obj = Path(model_path)
    model_path_obj.parent.mkdir(parents=True, exist_ok=True)

    try:
        # ============ 1. 数据加载 ============
        logger.info("=" * 50)
        logger.info("步骤 1/5: 加载数据...")
        data_load_start = time.time()

        from src.data_loader import (
            load_settlement_data,
            load_order_data,
            validate_settlement_schema,
            validate_order_schema
        )

        # 加载历史结算数据
        history_df = load_settlement_data(history_path)
        valid, missing = validate_settlement_schema(history_df)
        if not valid:
            logger.warning(f"历史结算数据缺少字段: {missing}，将跳过验证继续处理")

        # 加载当月医嘱数据
        orders_df = load_order_data(orders_path)
        valid, missing = validate_order_schema(orders_df)
        if not valid:
            logger.warning(f"当月医嘱数据缺少字段: {missing}，将跳过验证继续处理")

        data_load_time = time.time() - data_load_start
        logger.info(f"数据加载完成，耗时 {data_load_time:.2f}s")
        logger.info(f"  - 历史结算记录: {len(history_df)} 条")
        logger.info(f"  - 当月医嘱记录: {len(orders_df)} 条")

        # ============ 2. 特征工程 ============
        logger.info("=" * 50)
        logger.info("步骤 2/5: 特征工程...")
        feature_start = time.time()

        from src.feature_engine import FeaturePipeline

        pipeline = FeaturePipeline(history_df, orders_df)
        X, y = pipeline.transform()

        feature_time = time.time() - feature_start
        logger.info(f"特征工程完成，耗时 {feature_time:.2f}s")
        logger.info(f"  - 特征数量: {X.shape[1]}")
        logger.info(f"  - 正样本(拒付)比例: {y.mean()*100:.1f}%")

        # ============ 3. 模型训练/加载 ============
        logger.info("=" * 50)
        model_exists = model_path_obj.exists()
        if model_exists:
            logger.info("步骤 3/5: 加载已有模型...")
        else:
            logger.info("步骤 3/5: 训练新模型...")

        model_train_start = time.time()

        from src.model import train_model, load_model

        if model_exists:
            model = load_model(str(model_path_obj))
            logger.info(f"模型已加载: {model_path}")
        else:
            model = train_model(X, y)
            # 保存模型
            from src.model import save_model
            save_model(model, str(model_path_obj))
            logger.info(f"新模型已训练并保存: {model_path}")

        model_train_time = time.time() - model_train_start
        results["training_time"] = model_train_time
        logger.info(f"模型步骤完成，耗时 {model_train_time:.2f}s")

        # ============ 4. 风险评分 ============
        logger.info("=" * 50)
        logger.info("步骤 4/5: 风险评分...")
        pred_start = time.time()

        from src.risk_scorer import RiskScorer

        # 如果有医嘱数据，用来做当月预测；否则用历史数据
        if orders_df is not None and len(orders_df) > 0:
            # 提取有当月医嘱的病例
            scored_cases = _score_with_orders(
                pipeline, model, history_df, orders_df, model_path
            )
        else:
            scorer = RiskScorer(str(model_path_obj))
            scored_cases = scorer.score_cases(X, history_df['case_id'].tolist())
            scored_cases = scorer.add_case_details(scored_cases, history_df)

        pred_time = time.time() - pred_start
        results["prediction_time"] = pred_time
        results["cases_processed"] = len(scored_cases)
        logger.info(f"风险评分完成，耗时 {pred_time:.2f}s")
        logger.info(f"  - 评分病例数: {len(scored_cases)}")

        # 输出风险分布摘要
        if 'risk_tier' in scored_cases.columns:
            summary = scored_cases['risk_tier'].value_counts()
            logger.info("  - 风险分布:")
            for tier in ['高风险', '中风险', '低风险']:
                count = int(summary.get(tier, 0))
                pct = count / len(scored_cases) * 100 if len(scored_cases) > 0 else 0
                logger.info(f"    - {tier}: {count} 例 ({pct:.1f}%)")

        # ============ 5. 报告生成 ============
        logger.info("=" * 50)
        logger.info("步骤 5/5: 生成报告...")
        report_start = time.time()

        from src.llm_advisor import DenialAdvisor
        from src.report_generator.html_report import generate_html_report
        from src.report_generator.excel_export import generate_excel_export

        # 初始化 LLM 建议生成器
        advisor = DenialAdvisor()
        llm_mode = advisor.is_llm_mode()
        logger.info(f"  - LLM 建议模式: {'启用' if llm_mode else '降级(规则模板)'}")

        # 生成建议
        advice_dict = {}
        top_cases = scored_cases.sort_values('probability', ascending=False).head(20)
        for _, row in top_cases.iterrows():
            case_id = row['case_id']
            case_info = _extract_case_info(row, history_df)
            denial_risk = row['probability']
            advice_dict[case_id] = advisor.generate_advice(case_info, denial_risk)

        # 生成 HTML 报告
        if report_name == "auto":
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            html_file = f"risk_report_{timestamp}.html"
        else:
            html_file = f"{report_name}.html"

        html_path = output_path / html_file
        generate_html_report(
            scored_cases=scored_cases,
            output_path=str(html_path),
            title="医保拒付风险预测报告",
            case_details=history_df,
            advice_dict=advice_dict
        )
        logger.info(f"  - HTML 报告已生成: {html_path}")

        # 生成 Excel 导出
        excel_file = html_file.replace(".html", ".xlsx")
        excel_path = output_path / excel_file
        generate_excel_export(
            scored_cases=scored_cases,
            output_path=str(excel_path),
            case_details=history_df,
            advice_dict=advice_dict
        )
        logger.info(f"  - Excel 清单已生成: {excel_path}")

        report_time = time.time() - report_start
        results["report_time"] = report_time
        logger.info(f"报告生成完成，耗时 {report_time:.2f}s")

        # ============ 完成摘要 ============
        total_time = time.time() - start_time
        results["total_time"] = total_time

        logger.info("=" * 50)
        logger.info("【执行完成】")
        logger.info(f"  - 处理病例数: {results['cases_processed']}")
        logger.info(f"  - 模型训练时间: {results['training_time']:.2f}s")
        logger.info(f"  - 预测时间: {results['prediction_time']:.2f}s")
        logger.info(f"  - 报告生成时间: {results['report_time']:.2f}s")
        logger.info(f"  - 总耗时: {total_time:.2f}s")
        logger.info(f"  - 输出目录: {output_path}")
        logger.info(f"  - LLM 模式: {'启用' if llm_mode else '降级(规则模板)'}")

        # 打印 TOP 5 高风险病例
        logger.info("=" * 50)
        logger.info("【TOP 5 高风险病例】")
        top5 = scored_cases.sort_values('probability', ascending=False).head(5)
        for i, (_, row) in enumerate(top5.iterrows(), 1):
            prob_pct = row['probability'] * 100
            tier = row.get('risk_tier', '未知')
            diagnosis = row.get('diagnosis_main', '未知')
            logger.info(f"  {i}. {row['case_id']} | 概率 {prob_pct:.1f}% | {tier} | {diagnosis}")

    except Exception as e:
        results["status"] = "error"
        results["error"] = str(e)
        logger.error(f"Pipeline 执行出错: {e}")
        raise

    return results


def _score_with_orders(pipeline, model, history_df, orders_df, model_path):
    """基于当月医嘱数据进行风险评分"""
    # 为有当月医嘱的病例进行评分
    cases_with_orders = orders_df['case_id'].unique()

    # 筛选有当月医嘱的历史病例
    scored_dfs = []
    for case_id in cases_with_orders:
        case_history = history_df[history_df['case_id'] == case_id]
        if len(case_history) == 0:
            continue

        # 提取该病例当月的医嘱
        case_orders = orders_df[orders_df['case_id'] == case_id]

        # 重新构建特征管道
        from src.feature_engine import FeaturePipeline
        temp_pipeline = FeaturePipeline(case_history, case_orders)
        X, _ = temp_pipeline.transform()

        # 使用模型预测
        proba = model.predict_proba(X)[:, 1]

        from src.risk_scorer import RiskScorer
        scorer = RiskScorer(model_path)

        case_result = case_history.copy()
        case_result['probability'] = proba[0] if len(proba) > 0 else 0.0
        case_result['risk_tier'] = scorer._assign_tier(proba[0]) if len(proba) > 0 else '低风险'

        scored_dfs.append(case_result)

    if scored_dfs:
        scored_cases = pd.concat(scored_dfs, ignore_index=True)
    else:
        # 如果没有匹配的病例，使用全部历史数据
        from src.risk_scorer import RiskScorer
        scorer = RiskScorer(model_path)
        scored_cases = scorer.score_cases(X, history_df['case_id'].tolist())
        scored_cases = scorer.add_case_details(scored_cases, history_df)

    return scored_cases


def _extract_case_info(row, history_df):
    """从评分结果中提取病例信息"""
    case_id = row.get('case_id', '')

    # 尝试从 history_df 获取完整信息
    if case_id and case_id in history_df['case_id'].values:
        case_row = history_df[history_df['case_id'] == case_id].iloc[0]
        return {
            "case_id": case_id,
            "age": case_row.get('age', 0),
            "gender": case_row.get('gender', '未知'),
            "diagnosis_main": case_row.get('diagnosis_main', '未知'),
            "los": case_row.get('los', 0) if 'los' in case_row.index else 0,
            "total_cost": case_row.get('total_cost', 0),
            "drug_ratio": case_row.get('drug_ratio', 0) if 'drug_ratio' in case_row.index else 0,
            "lab_ratio": case_row.get('lab_ratio', 0) if 'lab_ratio' in case_row.index else 0,
            "surgery_ratio": case_row.get('surgery_ratio', 0) if 'surgery_ratio' in case_row.index else 0,
            "material_ratio": case_row.get('material_ratio', 0) if 'material_ratio' in case_row.index else 0,
            "high_risk_drug_flag": row.get('high_risk_drug_flag', '无'),
            "cc_flag": case_row.get('cc_flag', '无') if 'cc_flag' in case_row.index else '无',
            "patient_denial_history": case_row.get('patient_denial_history', 0) if 'patient_denial_history' in case_row.index else 0,
        }

    # 从 row 直接提取
    return {
        "case_id": case_id,
        "age": row.get('age', 0),
        "gender": row.get('gender', '未知'),
        "diagnosis_main": row.get('diagnosis_main', '未知'),
        "los": row.get('los', 0),
        "total_cost": row.get('total_cost', 0),
        "drug_ratio": row.get('drug_ratio', 0),
        "lab_ratio": row.get('lab_ratio', 0),
        "surgery_ratio": row.get('surgery_ratio', 0),
        "material_ratio": row.get('material_ratio', 0),
        "high_risk_drug_flag": row.get('high_risk_drug_flag', '无'),
        "cc_flag": row.get('cc_flag', '无'),
        "patient_denial_history": row.get('patient_denial_history', 0),
    }


def train_only(history_path: str, orders_path: str, model_path: str) -> dict:
    """
    仅训练模型，不生成报告

    Args:
        history_path: 历史结算数据路径
        orders_path: 当月医嘱数据路径
        model_path: 模型保存路径

    Returns:
        训练结果字典
    """
    logger.info("【训练模式】仅训练模型...")
    start_time = time.time()

    try:
        from src.data_loader import load_settlement_data, load_order_data
        from src.feature_engine import FeaturePipeline
        from src.model import train_model, save_model

        # 加载数据
        history_df = load_settlement_data(history_path)
        orders_df = load_order_data(orders_path)

        # 特征工程
        pipeline = FeaturePipeline(history_df, orders_df)
        X, y = pipeline.transform()

        # 训练模型
        model = train_model(X, y)
        save_model(model, model_path)

        training_time = time.time() - start_time

        logger.info("【训练完成】")
        logger.info(f"  - 特征数量: {X.shape[1]}")
        logger.info(f"  - 正样本(拒付)比例: {y.mean()*100:.1f}%")
        logger.info(f"  - 训练耗时: {training_time:.2f}s")
        logger.info(f"  - 模型已保存: {model_path}")

        return {
            "status": "success",
            "training_time": training_time,
            "features": X.shape[1],
            "positive_rate": float(y.mean()),
            "model_path": model_path
        }

    except Exception as e:
        logger.error(f"训练失败: {e}")
        return {
            "status": "error",
            "error": str(e)
        }


def predict_only(
    history_path: str,
    orders_path: str,
    model_path: str,
    output_dir: str
) -> dict:
    """
    加载已有模型，仅进行预测和报告生成

    Args:
        history_path: 历史结算数据路径
        orders_path: 当月医嘱数据路径
        model_path: 模型加载路径
        output_dir: 输出目录

    Returns:
        预测结果字典
    """
    import pandas as pd

    logger.info("【预测模式】加载模型并预测...")
    start_time = time.time()

    model_path_obj = Path(model_path)
    if not model_path_obj.exists():
        logger.error(f"模型文件不存在: {model_path}，请先使用 --train-only 训练模型")
        return {
            "status": "error",
            "error": f"模型文件不存在: {model_path}"
        }

    try:
        from src.data_loader import load_settlement_data, load_order_data
        from src.feature_engine import FeaturePipeline
        from src.model import load_model
        from src.risk_scorer import RiskScorer
        from src.llm_advisor import DenialAdvisor
        from src.report_generator.html_report import generate_html_report
        from src.report_generator.excel_export import generate_excel_export

        # 加载数据
        history_df = load_settlement_data(history_path)
        orders_df = load_order_data(orders_path)

        # 特征工程
        pipeline = FeaturePipeline(history_df, orders_df)
        X, _ = pipeline.transform()

        # 加载模型
        model = load_model(str(model_path_obj))
        logger.info(f"模型已加载: {model_path}")

        # 风险评分
        scorer = RiskScorer(str(model_path_obj))
        scored_cases = scorer.score_cases(X, history_df['case_id'].tolist())
        scored_cases = scorer.add_case_details(scored_cases, history_df)

        # 生成建议
        advisor = DenialAdvisor()
        advice_dict = {}
        top_cases = scored_cases.sort_values('probability', ascending=False).head(20)
        for _, row in top_cases.iterrows():
            case_id = row['case_id']
            case_info = _extract_case_info(row, history_df)
            denial_risk = row['probability']
            advice_dict[case_id] = advisor.generate_advice(case_info, denial_risk)

        # 生成报告
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        html_path = output_path / f"risk_report_{timestamp}.html"
        excel_path = output_path / f"risk_report_{timestamp}.xlsx"

        generate_html_report(
            scored_cases=scored_cases,
            output_path=str(html_path),
            case_details=history_df,
            advice_dict=advice_dict
        )

        generate_excel_export(
            scored_cases=scored_cases,
            output_path=str(excel_path),
            case_details=history_df,
            advice_dict=advice_dict
        )

        prediction_time = time.time() - start_time

        # 输出摘要
        summary = scored_cases['risk_tier'].value_counts()
        logger.info("【预测完成】")
        logger.info(f"  - 评分病例数: {len(scored_cases)}")
        for tier in ['高风险', '中风险', '低风险']:
            count = int(summary.get(tier, 0))
            pct = count / len(scored_cases) * 100 if len(scored_cases) > 0 else 0
            logger.info(f"    - {tier}: {count} 例 ({pct:.1f}%)")
        logger.info(f"  - 预测耗时: {prediction_time:.2f}s")
        logger.info(f"  - HTML 报告: {html_path}")
        logger.info(f"  - Excel 清单: {excel_path}")

        return {
            "status": "success",
            "cases_processed": len(scored_cases),
            "prediction_time": prediction_time,
            "html_report": str(html_path),
            "excel_report": str(excel_path)
        }

    except Exception as e:
        logger.error(f"预测失败: {e}")
        return {
            "status": "error",
            "error": str(e)
        }


def main():
    """CLI 主函数"""
    parser = argparse.ArgumentParser(
        description="医保拒付预测警报器 - 基于当月医嘱数据滚动预测结算风险",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 完整流程（训练 + 预测 + 报告）
  python -m src.main --history data/historical_settlement_100.csv --orders data/monthly_orders_50.csv --output output/

  # 仅训练模型
  python -m src.main --history data/historical_settlement_100.csv --orders data/monthly_orders_50.csv --train-only

  # 仅预测（使用已有模型）
  python -m src.main --history data/historical_settlement_100.csv --orders data/monthly_orders_50.csv --predict-only

  # 指定模型路径和报告名称
  python -m src.main --history data/historical_settlement_100.csv --orders data/monthly_orders_50.csv --model models/my_model.pkl --report-name my_report --output output/
        """
    )

    parser.add_argument(
        "--history",
        type=str,
        required=True,
        help="历史结算数据路径 (CSV/Excel)"
    )

    parser.add_argument(
        "--orders",
        type=str,
        required=True,
        help="当月医嘱数据路径 (CSV/Excel)"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="models/denial_model.pkl",
        help="模型保存/加载路径 (默认: models/denial_model.pkl)"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="output/",
        help="输出目录 (默认: output/)"
    )

    parser.add_argument(
        "--report-name",
        type=str,
        default="auto",
        help="报告文件名（不含扩展名，默认自动生成带时间戳）"
    )

    parser.add_argument(
        "--train-only",
        action="store_true",
        help="仅训练模型，不生成报告"
    )

    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="加载已有模型，仅进行预测"
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="显示详细日志"
    )

    args = parser.parse_args()

    # 设置日志级别
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # 检查输入文件
    if not os.path.exists(args.history):
        logger.error(f"历史结算数据文件不存在: {args.history}")
        sys.exit(1)

    if not os.path.exists(args.orders):
        logger.error(f"当月医嘱数据文件不存在: {args.orders}")
        sys.exit(1)

    # 执行对应模式
    if args.train_only:
        result = train_only(args.history, args.orders, args.model)
        if result["status"] == "error":
            sys.exit(1)
    elif args.predict_only:
        result = predict_only(args.history, args.orders, args.model, args.output)
        if result["status"] == "error":
            sys.exit(1)
    else:
        result = run_pipeline(
            args.history,
            args.orders,
            args.model,
            args.output,
            args.report_name
        )
        if result["status"] == "error":
            sys.exit(1)


if __name__ == "__main__":
    main()