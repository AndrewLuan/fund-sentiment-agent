# 功能概述：在既有配对模拟账户事务内应用一条已核验的双臂动作。
# 主要职责：apply_pair_tx 复用 PaperStore 的订单检查并在同一事务保存回执；
# read_pair_tx 核对已保存回执与当前模拟建议，供外层恢复。
# 代码库关系：调用方负责复核动作证明、载体绑定、专用隔离栏及账本锁，并持有 SQLite 写事务。
# 输入输出与副作用：修改传入的模拟账户事务；调用方负责最终复核、提交、恢复与写后观察。
# 本模块没有命令行或日程入口，返回结果不授予主账户或真实资金交易权限。

import json
from decimal import Decimal
from pathlib import Path

from . import paid_shadow_adoption_action as actions
from . import paid_shadow_adoption_fallback as fallback
from . import paired_portfolio_protocol as directories
from . import provisional_paired_daily as daily
from . import provisional_paired_store as paired
from .paper import PaperStore, _instant

_TABLE = "paid_adoption_pair_receipts"


def _validate_table(db):
    cols = db.execute(f"PRAGMA table_info({_TABLE})").fetchall()
    if [(col[1], col[2], col[5]) for col in cols] != [
        ("action_id", "TEXT", 1),
        ("payload", "TEXT", 0),
    ] or db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='trigger' AND tbl_name=?", (_TABLE,)
    ).fetchone():
        raise ValueError("paired receipt schema invalid")


def _validated_view(db, path, clock, carrier_identity_sha256):
    if not db.in_transaction:
        raise ValueError("active paired transaction required")
    path = Path(path)
    if path.is_symlink() or Path(
        db.execute("PRAGMA database_list").fetchone()[2]
    ).resolve() != path.resolve(strict=True):
        raise ValueError("paired transaction identity mismatch")
    view = paired._inspect_db(db, now=_instant(clock()))
    if view["identity_sha256"] != carrier_identity_sha256:
        raise ValueError("paired carrier identity differs")
    return path, view


def _validate_action(verified_action):
    event = verified_action["event"]
    if (
        event["record_id"] != verified_action["action_id"]
        or event["record_id"] != directories._digest(event["identity"])
        or event["event_sha256"]
        != directories._digest(
            {key: value for key, value in event.items() if key != "event_sha256"}
        )
    ):
        raise ValueError("action event identity invalid")
    module = fallback if event["identity"].get("kind") == "baseline_fallback_v1" else actions
    if module is fallback:
        fallback.validate_identity(event["identity"])
    else:
        actions._validate_identity(event["identity"])
    if event["identity"]["source_hashes"] != module._source():
        raise ValueError("action source changed")
    return event


def _validate_receipt(payload, action_id, event, view):
    identity = event["identity"]
    if (
        payload.get("action_id") != action_id
        or payload.get("action_event_sha256") != event["event_sha256"]
        or payload.get("carrier_identity_sha256") != view["identity_sha256"]
        or payload.get("fund_code") != identity["fund_code"]
        or payload.get("target_date") != identity["target_date"]
        or payload.get("payload_sha256")
        != directories._digest(
            {key: value for key, value in payload.items() if key != "payload_sha256"}
        )
    ):
        raise ValueError("paired receipt identity invalid")
    arms = payload["arms"]
    if set(arms) != {"baseline", "candidate"}:
        raise ValueError("paired receipt arms invalid")
    for arm, item in arms.items():
        state = view["accounts"].get(item["account_id"])
        if state is None or state["policy"]["arm"] != arm:
            raise ValueError("paired receipt account invalid")
        saved = item["advice"]
        advice_intent = saved["intent"]
        if (
            advice_intent["fund_code"] != identity["fund_code"]
            or advice_intent["execution_date"] != identity["target_date"]
            or advice_intent["prediction_id"] != identity["prediction_id"]
            or advice_intent["action"] != identity[f"{arm}_action"]
            or _instant(advice_intent["deadline"]) != _instant(identity["decision"]["deadline"])
            or Decimal(str(advice_intent["probability"])) != Decimal(identity["nav_p_up"])
        ):
            raise ValueError("paired receipt action differs")
        matches = [
            row
            for row in state.get("advices", [])
            if row["intent"]["request_id"] == saved["intent"]["request_id"]
        ]
        if len(matches) != 1 or matches[0] != saved or item["intent"] != saved["intent"]:
            raise ValueError("paired receipt advice changed")


def read_pair_tx(db, *, paired_path, clock, verified_action, carrier_identity_sha256):
    """在事务内复核已有双臂回执，允许调用方提供已验证的历史动作。"""
    _, view = _validated_view(db, paired_path, clock, carrier_identity_sha256)
    if (
        verified_action.get("status") != "locally_recorded"
        or verified_action.get("order_authorized") is not False
    ):
        raise ValueError("verified action required")
    event = _validate_action(verified_action)
    if (
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (_TABLE,)
        ).fetchone()
        is None
    ):
        return {"status": "waiting", "reason": "paired_receipt_unavailable"}
    _validate_table(db)
    row = db.execute(
        f"SELECT payload FROM {_TABLE} WHERE action_id=?", (verified_action["action_id"],)
    ).fetchone()
    if row is None:
        return {"status": "waiting", "reason": "paired_receipt_unavailable"}
    payload = paired._read_json(row[0])
    _validate_receipt(payload, verified_action["action_id"], event, view)
    return {"status": "observed", "receipt": payload, "main_strategy_authorized": False}


def apply_pair_tx(db, *, paired_path, clock, verified_action, carrier_identity_sha256):
    """在调用方事务内执行两臂；任何一臂失败时撤销本次两臂修改。"""
    path, view = _validated_view(db, paired_path, clock, carrier_identity_sha256)
    if (
        verified_action.get("status") != "locally_recorded"
        or verified_action.get("execution_valid") is not True
        or verified_action.get("order_authorized") is not False
    ):
        raise ValueError("verified current action required")
    identity = _validate_action(verified_action)["identity"]
    if _instant(clock()) >= _instant(identity["decision"]["deadline"]):
        raise ValueError("action deadline passed")
    policy = view["identity"]["protocol"]
    if identity["fund_code"] not in policy["funds"]:
        raise ValueError("fund outside paired carrier")
    arms = {
        state["policy"]["arm"]: (account_id, state)
        for account_id, state in view["accounts"].items()
    }
    if set(arms) != {"baseline", "candidate"} or len(view["accounts"]) != 2:
        raise ValueError("paired arms unavailable")
    decision = {
        "fund_code": identity["fund_code"],
        "target_nav_date": identity["target_date"],
        "prediction_id": identity["prediction_id"],
        "deadline": identity["decision"]["deadline"],
        "nav_p_up": float(identity["nav_p_up"]),
        "baseline_action": identity["baseline_action"],
        "candidate_action": identity["candidate_action"],
        "candidate_reason": "baseline_fallback"
        if identity.get("kind") == "baseline_fallback_v1"
        else "paid_model_gate",
    }
    store = object.__new__(PaperStore)
    store.path, store.clock = str(path.resolve()), clock
    db.execute("SAVEPOINT paid_adoption_pair")
    try:
        db.execute(
            f"CREATE TABLE IF NOT EXISTS {_TABLE} (action_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        _validate_table(db)
        prior = read_pair_tx(
            db,
            paired_path=path,
            clock=clock,
            verified_action=verified_action,
            carrier_identity_sha256=carrier_identity_sha256,
        )
        if prior["status"] == "observed":
            db.execute("RELEASE SAVEPOINT paid_adoption_pair")
            return {
                "status": "existing",
                "receipt": prior["receipt"],
                "commit_by_caller": True,
                "main_strategy_authorized": False,
            }
        for action_id, raw in db.execute(f"SELECT action_id, payload FROM {_TABLE}"):
            item = paired._read_json(raw)
            if item.get("payload_sha256") != directories._digest(
                {key: value for key, value in item.items() if key != "payload_sha256"}
            ):
                raise ValueError("paired receipt identity invalid")
            if (item.get("fund_code"), item.get("target_date")) == (
                identity["fund_code"],
                identity["target_date"],
            ):
                raise ValueError("fund and target already have paired action")
        result = {
            arm: daily._execute_arm(
                store, db, account_id, arm, {"decision": {"comparison": decision}}, state, policy
            )
            for arm, (account_id, state) in arms.items()
        }
        if _instant(clock()) >= _instant(identity["decision"]["deadline"]):
            raise ValueError("paired transaction crossed deadline")
        receipt = {
            "action_id": verified_action["action_id"],
            "action_event_sha256": verified_action["event"]["event_sha256"],
            "carrier_identity_sha256": carrier_identity_sha256,
            "fund_code": identity["fund_code"],
            "target_date": identity["target_date"],
            "arms": result,
        }
        receipt["payload_sha256"] = directories._digest(receipt)
        db.execute(
            f"INSERT INTO {_TABLE} VALUES (?, ?)",
            (verified_action["action_id"], json.dumps(receipt, ensure_ascii=False, sort_keys=True)),
        )
        db.execute("RELEASE SAVEPOINT paid_adoption_pair")
    except Exception:
        db.execute("ROLLBACK TO SAVEPOINT paid_adoption_pair")
        db.execute("RELEASE SAVEPOINT paid_adoption_pair")
        raise
    return {
        "status": "staged",
        "arms": result,
        "receipt": receipt,
        "commit_by_caller": True,
        "main_strategy_authorized": False,
    }
