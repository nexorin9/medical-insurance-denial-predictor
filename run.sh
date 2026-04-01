#!/bin/bash

# 医保拒付预测警报器 - 运行脚本
# 用法: bash run.sh

# 设置项目根目录
PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT"

echo "=========================================="
echo "医保拒付预测警报器"
echo "=========================================="

# 默认参数
HISTORY_DATA="${PROJECT_ROOT}/data/historical_settlement_100.csv"
ORDERS_DATA="${PROJECT_ROOT}/data/monthly_orders_50.csv"
MODEL_PATH="${PROJECT_ROOT}/models/denial_model.pkl"
OUTPUT_DIR="${PROJECT_ROOT}/output"

# 创建必要目录
mkdir -p "${PROJECT_ROOT}/models"
mkdir -p "$OUTPUT_DIR"

# 检查数据文件
if [ ! -f "$HISTORY_DATA" ]; then
    echo "错误: 历史结算数据文件不存在: $HISTORY_DATA"
    echo "请先准备数据文件，或修改 run.sh 中的 HISTORY_DATA 变量"
    exit 1
fi

if [ ! -f "$ORDERS_DATA" ]; then
    echo "错误: 当月医嘱数据文件不存在: $ORDERS_DATA"
    echo "请先准备数据文件，或修改 run.sh 中的 ORDERS_DATA 变量"
    exit 1
fi

# 解析命令行参数
MODE="${1:-full}"  # 默认完整流程

case "$MODE" in
    full)
        echo "模式: 完整流程（训练 + 预测 + 报告）"
        python -m src.main \
            --history "$HISTORY_DATA" \
            --orders "$ORDERS_DATA" \
            --model "$MODEL_PATH" \
            --output "$OUTPUT_DIR"
        ;;
    train-only)
        echo "模式: 仅训练模型"
        python -m src.main \
            --history "$HISTORY_DATA" \
            --orders "$ORDERS_DATA" \
            --model "$MODEL_PATH" \
            --train-only
        ;;
    predict-only)
        echo "模式: 仅预测（使用已有模型）"
        python -m src.main \
            --history "$HISTORY_DATA" \
            --orders "$ORDERS_DATA" \
            --model "$MODEL_PATH" \
            --output "$OUTPUT_DIR" \
            --predict-only
        ;;
    *)
        echo "用法: bash run.sh [full|train-only|predict-only]"
        echo ""
        echo "模式说明:"
        echo "  full         - 完整流程（训练 + 预测 + 报告）(默认)"
        echo "  train-only   - 仅训练模型"
        echo "  predict-only - 仅预测（需要已有模型）"
        exit 1
        ;;
esac

echo ""
echo "=========================================="
echo "执行完成"
echo "=========================================="
echo "输出目录: $OUTPUT_DIR"
ls -la "$OUTPUT_DIR" 2>/dev/null || true