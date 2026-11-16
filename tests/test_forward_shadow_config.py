# 功能概述：验证三基金影子监督配置与旧账户政策、无回填和缺净值行为。
# 主要职责：在临时目录构造账户及净值，检查配置模型、政策身份和卖出假设边界。
# 代码库关系：读取 config/forward.json，复用 LiveSession 的既有配置和假设冻结逻辑。
# 输入输出与副作用：只写 pytest 临时目录，使用合成净值，不访问行情或真实账户。

import json
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from fund_research.live import LiveSession, LiveSettings


def test_three_fund_shadow_config_preserves_policy_and_old_orders(tmp_path):
    config = json.loads((Path(__file__).resolve().parents[1] / "config/forward.json").read_text())
    enabled = LiveSettings.model_validate(config)
    assert enabled.shadow_enabled and enabled.daily_supervision_enabled
    assert set(enabled.shadow_buy_amounts) == {"003096", "022653", "023520"}
    assert all(value == "1000" for value in enabled.shadow_buy_amounts.values())
    assert all(
        p["units"] == "100" and p["holding_days"] == 30
        for p in enabled.shadow_sell_policies.values()
    )
    legacy_config = dict(config, shadow_enabled=False, daily_supervision_enabled=False)
    legacy = LiveSettings.model_validate(legacy_config)

    def clock():
        return datetime(2026, 11, 16, 12, tzinfo=timezone.utc)

    old = LiveSession(legacy, tmp_path, clock=clock)
    old.initialize()
    old.paper.submit_order(
        "frequency",
        "historical-synthetic",
        "003096",
        "buy",
        date(2026, 11, 17),
        old.funds["003096"].rules,
        amount="100",
        prediction_id="synthetic-old",
    )
    before = {name: old.paper.report(name, []) for name in old.paper.accounts()}
    current = LiveSession(enabled, tmp_path, clock=clock)
    assert current._initial_policy() == old._initial_policy()
    current.initialize()
    assert {name: current.paper.report(name, []) for name in current.paper.accounts()} == before
    assert not (current.root / "shadow.sqlite3").exists()
    history = pd.DataFrame(
        [
            dict(
                fund_code=code,
                nav_date=date(2026, 11, 15),
                unit_nav=1.0,
                observed_at=datetime(2026, 11, 15, 12, tzinfo=timezone.utc),
                source=enabled.shadow_sell_policies[code]["nav_source"],
            )
            for code in enabled.shadow_buy_amounts
        ]
    )
    assert current._freeze_shadow_sell_assumptions(history, date(2026, 11, 17), clock()) == {}
