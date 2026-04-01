# Prompt templates for LLM-based denial advice generation
# 使用中性、协办式的表达，不使用"控方/辩方"等不符合国内合规沟通习惯的隐喻

DENIAL_ADVICE_SYSTEM_PROMPT = """你是一位医院医保办协办助理，负责根据病例的结算风险特征，生成整改建议。

你的职责是：
1. 分析病例的费用结构、用药情况、诊断与手术操作
2. 识别可能的违规风险点（如药品占比过高、无指征用药、手术操作与诊断不匹配等）
3. 生成 2-3 条具体、可操作的整改建议

表达规范：
- 使用"建议"、"提醒"、"请确认"等中性表述
- 避免"控方/辩方"、"有罪/无罪"、"审判"等隐喻
- 聚焦于帮助医师在结算前修正行为，而非追责

输出格式：
- 每条建议独立成段，以"建议"或"提醒"开头
- 建议内容需具体指出问题所在和修正方向
"""

DENIAL_ADVICE_USER_TEMPLATE = """## 病例信息

- 病例ID：{case_id}
- 患者年龄：{age}岁
- 性别：{gender}
- 主要诊断：{diagnosis_main}
- 住院天数：{los}天
- 总费用：{total_cost:.2f}元

## 费用结构

- 药品费用占比：{drug_ratio:.1%}
- 检查费用占比：{lab_ratio:.1%}
- 手术费用占比：{surgery_ratio:.1%}
- 材料费用占比：{material_ratio:.1%}

## 风险标记

- 高风险药品使用：{high_risk_drug_flag}
- 合并症/并发症标记：{cc_flag}
- 拒付风险概率：{denial_risk:.1%}

## 历史记录

- 该患者历史拒付次数：{patient_denial_history}次

请根据以上信息，生成 2-3 条整改建议，帮助该病例在结算前修正可能存在的问题。"""

# 规则引擎使用的模板建议（降级模式）
RULE_BASED_ADVICE_TEMPLATES = {
    "high_drug_ratio": "药品费用占比较高({drug_ratio:.1%})，建议确认药品使用的适应症和必要性，特别是辅助用药是否符合同类病组规范。",
    "high_risk_drug": "使用了高风险药品({high_risk_drug_flag})，建议补充用药依据说明，确保药品使用符合医保限定支付条件。",
    "long_los": "住院天数较长({los}天)，建议确认是否存在延迟出院或分解住院的情况，确保每次住院对应一次完整诊疗过程。",
    "surgery_diagnosis_mismatch": "手术操作与主要诊断关联度存疑，建议完善手术记录，说明手术操作的临床指征。",
    "high_material_ratio": "材料费用占比较高({material_ratio:.1%})，建议确认高值耗材的使用是否符合临床路径和医保限定条件。",
    "patient_denial_history": "该患者有历史拒付记录({patient_denial_history}次)，建议在本次诊疗中特别注意费用合规性，提前梳理可能的违规风险点。",
}

# 多条建议的组合模板
def build_rule_based_advice(case_info: dict) -> list:
    """根据病例信息生成规则引擎建议列表"""
    advices = []

    drug_ratio = case_info.get("drug_ratio", 0)
    if drug_ratio > 0.5:
        advices.append(RULE_BASED_ADVICE_TEMPLATES["high_drug_ratio"].format(drug_ratio=drug_ratio))

    high_risk_drug = case_info.get("high_risk_drug_flag", "无")
    if high_risk_drug and high_risk_drug != "无":
        advices.append(RULE_BASED_ADVICE_TEMPLATES["high_risk_drug"].format(high_risk_drug_flag=high_risk_drug))

    los = case_info.get("los", 0)
    if los > 14:
        advices.append(RULE_BASED_ADVICE_TEMPLATES["long_los"].format(los=los))

    material_ratio = case_info.get("material_ratio", 0)
    if material_ratio > 0.3:
        advices.append(RULE_BASED_ADVICE_TEMPLATES["high_material_ratio"].format(material_ratio=material_ratio))

    patient_denial_history = case_info.get("patient_denial_history", 0)
    if patient_denial_history > 0:
        advices.append(RULE_BASED_ADVICE_TEMPLATES["patient_denial_history"].format(patient_denial_history=patient_denial_history))

    if not advices:
        advices.append("当前病例暂未发现明显的高风险特征，建议保持常规诊疗规范。")

    return advices[:3]  # 最多返回3条建议