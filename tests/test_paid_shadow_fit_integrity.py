# 功能概述：检查到账影子模型拟合依赖的加载代码身份。
# 输入输出与副作用：仅在内存中修改函数代码并由 pytest 恢复，不读写真实账户。

import pytest

from fund_research import paid_shadow_model as model


def _replacement(*_args, **_kwargs):
    return None


@pytest.mark.parametrize(
    ("function", "candidate"),
    [
        (model.trade_learning.candidate_feature_values, "numeric_logistic"),
        (model.trade_learning.candidate_feature_values, "char_tfidf_logistic"),
        (model.experiment._pipeline, "numeric_logistic"),
        (model.attitude.build_candidate, "char_tfidf_logistic"),
    ],
)
def test_in_place_function_code_change_is_rejected(monkeypatch, function, candidate):
    model._fit_integrity(candidate)
    monkeypatch.setattr(function, "__code__", _replacement.__code__)
    with pytest.raises(ValueError, match="model_fit_bindings_changed"):
        model._fit_integrity(candidate)
