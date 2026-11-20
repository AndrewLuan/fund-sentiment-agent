"""验证新建议优先及可复现顺序。"""

import json
from datetime import datetime, timezone

from fund_research import shadow_advice_horizon_priority as priority


def test_unbound_timely_advice_precedes_history_and_uses_earliest_deadline():
    now = datetime(2025, 3, 3, 12, 30, tzinfo=timezone.utc)

    def row(scenario, deadline, status="submitted"):
        return (
            scenario,
            json.dumps(
                {
                    "intent": {
                        "request_id": scenario,
                        "fund_code": "000001",
                        "prediction_id": "prediction",
                        "execution_date": "2025-03-04",
                        "deadline": deadline,
                        "probability": 0.7,
                        "action": "buy",
                    }
                }
            ),
            status,
            None,
        )

    rows = [
        row("bound", "2025-03-03T12:31:00Z"),
        row("new-late", "2025-03-03T12:40:00Z"),
        row("new-b", "2025-03-03T12:35:00Z"),
        row("old", "2025-03-03T12:20:00Z"),
        row("new-a", "2025-03-03T12:35:00Z"),
    ]
    ordered = priority.order_rows(rows, now=now, bound_scenarios={"bound"})
    assert [row[0] for row in ordered] == ["new-a", "new-b", "new-late", "old", "bound"]
    assert priority.order_rows(list(reversed(rows)), now=now, bound_scenarios={"bound"}) == ordered
    assert [
        row[0]
        for row in ordered
        if priority.is_timely_unbound(row, now=now, bound_scenarios={"bound"})
    ] == ["new-a", "new-b", "new-late"]
    at_deadline = datetime(2025, 3, 3, 12, 35, tzinfo=timezone.utc)
    assert not priority.is_timely_unbound(rows[2], now=at_deadline, bound_scenarios=set())
    assert [row[0] for row in priority.order_timely(rows, now=now)] == [
        "bound",
        "new-a",
        "new-b",
        "new-late",
    ]
