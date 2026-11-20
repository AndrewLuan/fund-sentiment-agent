# 功能概述：验证到账影子模型固定 v1 特征与冻结研究样本的对应关系。
# 主要职责：project 从样本原顺序构造数值概率或字符模型文本，保留重复证据。
# 代码库关系：由 paid_shadow_model 的版本化读取器调用，格式对应现有 trade_learning 特征。
# 输入输出与副作用：只读取调用方提供的样本，不加载模型、文件或归档代码。


def project(candidate, samples):
    """按已登记候选的 v1 规则返回相应模型输入。"""
    if candidate == "numeric_logistic":
        return {"p_up": [row["features"]["p_up"] for row in samples]}
    if candidate == "char_tfidf_logistic":
        return [
            "\n".join(item["content"] for item in row["features"]["evidence"]) for row in samples
        ]
    raise ValueError("unsupported_candidate")
