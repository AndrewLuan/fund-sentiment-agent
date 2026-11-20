# 功能概述：离线验证通用配对载体本金、余数与旧身份兼容。
# 主要职责：构造合成 v2/v3 策略，检查额度校验、登记配置和双臂建账。
# 代码库关系：覆盖 generic_paired_carrier_policy、registry 和 provisional_paired_store。
# 输入输出与副作用：仅使用临时 SQLite 文件，失败时由 pytest 报告断言。

from copy import deepcopy
from decimal import Decimal
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from test_generic_paired_carrier_store import generic_policy, initialize

from fund_research import generic_paired_carrier_policy as models
from fund_research import generic_paired_carrier_registry as registry
from fund_research import paired_store
from fund_research import provisional_paired_store as store
from fund_research.paired_portfolio_protocol import _digest


def v3():
    value = generic_policy()
    fund = next(iter(value["funds"].values()))
    value.update(
        schema_version="generic_paired_carrier_v3",
        initial_cash="100.00",
        equal_sleeve_cap="33.33",
        cash_reserve="0.01",
        funds={code: deepcopy(fund) for code in ("003096", "022653", "023520")},
    )
    for item in value["funds"].values():
        item["initial_budget"] = "33.33"
    return value


def test_v3_cash_and_store_identity(tmp_path):
    value = models.parse_generic_policy(v3()).model_dump(mode="json")
    assert models.is_generic_schema(value["schema_version"])
    result = initialize(tmp_path / "account.sqlite3", value)
    assert store._kind(result["identity"]) == store._KIND_V3
    assert {Decimal(row["initial_cash"]) for row in result["accounts"].values()} == {Decimal("100")}
    assert {Decimal(row["cash"]) for row in result["accounts"].values()} == {Decimal("100")}
    assert store._identity(**result["identity"]) == result["identity"]


@pytest.mark.parametrize("change", ["total", "negative", "precision", "unequal", "nan", "cap"])
def test_v3_invalid_allocations_rejected(change):
    value = v3()
    if change == "total":
        value["cash_reserve"] = "0.02"
    elif change == "negative":
        value["cash_reserve"] = "-0.01"
    elif change == "precision":
        value["initial_cash"] = "100.001"
    elif change == "unequal":
        value["funds"]["003096"]["initial_budget"] = "33.32"
        value["cash_reserve"] = "0.02"
    elif change == "nan":
        value["cash_reserve"] = "NaN"
    else:
        value["equal_sleeve_cap"] = "33.34"
    with pytest.raises(ValidationError):
        models.parse_generic_policy(value)


@pytest.mark.parametrize(
    ("cash", "cap", "amounts", "reserve"),
    [
        ("100000.01", "33333.34", ("33333.34", "33333.34", "33333.33"), "0.00"),
        ("100000.00", "33333.33", ("33333.33", "33333.33", "33333.33"), "0.01"),
    ],
)
def test_v3_sequential_full_buy_allocation(cash, cap, amounts, reserve):
    value = v3()
    value.update(initial_cash=cash, equal_sleeve_cap=cap, cash_reserve=reserve)
    for code, amount in zip(sorted(value["funds"]), amounts):
        value["funds"][code]["initial_budget"] = amount
    assert models.parse_generic_policy(value).model_dump(mode="json")["cash_reserve"] == reserve
    if amounts[0] != amounts[-1]:
        value["funds"]["003096"]["initial_budget"] = amounts[-1]
        value["funds"]["023520"]["initial_budget"] = amounts[0]
        with pytest.raises(ValidationError, match="sequential allocation"):
            models.parse_generic_policy(value)


def test_v3_configuration_checks_cash_and_amounts():
    value = v3()
    rules = {
        key: SimpleNamespace(rules=models.FundProtocol.model_validate(item).rules)
        for key, item in value["funds"].items()
    }
    session = SimpleNamespace(
        funds=rules,
        settings=SimpleNamespace(
            enabled=True,
            buy_threshold=0.55,
            sell_threshold=0.45,
            initial_cash=100,
            forecast_time="20:40",
        ),
    )
    assert Decimal(registry._configuration(session, value)["initial_cash"]) == 100
    session.settings.initial_cash = 101
    with pytest.raises(ValueError, match="configuration mismatch"):
        registry._configuration(session, value)


def test_v2_identity_unchanged_and_unknown_versions_rejected():
    old = generic_policy()
    expected = models.GenericPairedCarrierPolicy.model_validate(old).model_dump(mode="json")
    assert models.parse_generic_policy(old).model_dump(mode="json") == expected
    ident = store._identity(old, "event", "a" * 64)
    assert _digest(ident) == "9915100f992dd61798188ce27c1b071ddcafdae66165f31f28be4d21f4b49765"
    assert store._kind(ident) == store._KIND_V2
    assert {Decimal(row["initial_cash"]) for row in paired_store._states(ident)} == {
        Decimal("1000")
    }
    assert not models.is_generic_schema("generic_paired_carrier_v4")
    with pytest.raises(ValueError, match="unknown generic"):
        models.parse_generic_policy({**old, "schema_version": "generic_paired_carrier_v4"})
