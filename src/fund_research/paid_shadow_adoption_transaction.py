# 功能概述：在既有配对模拟账户事务内应用一条已核验的双臂动作。
# 主要职责：apply_pair_tx 复用 PaperStore 与 provisional_paired_daily 的现金、份额和订单检查。
# 代码库关系：调用方负责复核动作证明、载体绑定、专用隔离栏及账本锁，并持有 SQLite 写事务。
# 输入输出与副作用：修改传入的模拟账户事务；调用方负责最终复核、提交、恢复与写后观察。
# 本模块没有命令行或日程入口，返回结果不授予主账户或真实资金交易权限。

from pathlib import Path

from . import paid_shadow_adoption_action as actions
from . import provisional_paired_daily as daily
from . import provisional_paired_store as paired
from .paper import PaperStore, _instant


def apply_pair_tx(db, *, paired_path, clock, verified_action, carrier_identity_sha256):
    """在调用方事务内执行两臂；任何一臂失败时撤销本次两臂修改。"""
    if not db.in_transaction:
        raise ValueError("active paired transaction required")
    path = Path(paired_path)
    if path.is_symlink() or Path(
        db.execute("PRAGMA database_list").fetchone()[2]
    ).resolve() != path.resolve(strict=True):
        raise ValueError("paired transaction identity mismatch")
    if (
        verified_action.get("status") != "locally_recorded"
        or verified_action.get("execution_valid") is not True
        or verified_action.get("order_authorized") is not False
    ):
        raise ValueError("verified current action required")
    identity = verified_action["event"]["identity"]
    actions._validate_identity(identity)
    if identity["source_hashes"] != actions._source():
        raise ValueError("action source changed")
    if _instant(clock()) >= _instant(identity["decision"]["deadline"]):
        raise ValueError("action deadline passed")
    view = paired._inspect_db(db, now=_instant(clock()))
    if view["identity_sha256"] != carrier_identity_sha256:
        raise ValueError("paired carrier identity differs")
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
        "candidate_reason": "paid_model_gate",
    }
    store = object.__new__(PaperStore)
    store.path, store.clock = str(path.resolve()), clock
    db.execute("SAVEPOINT paid_adoption_pair")
    try:
        result = {
            arm: daily._execute_arm(
                store, db, account_id, arm, {"decision": {"comparison": decision}}, state, policy
            )
            for arm, (account_id, state) in arms.items()
        }
        if _instant(clock()) >= _instant(identity["decision"]["deadline"]):
            raise ValueError("paired transaction crossed deadline")
        db.execute("RELEASE SAVEPOINT paid_adoption_pair")
    except Exception:
        db.execute("ROLLBACK TO SAVEPOINT paid_adoption_pair")
        db.execute("RELEASE SAVEPOINT paid_adoption_pair")
        raise
    return {
        "status": "staged",
        "arms": result,
        "commit_by_caller": True,
        "main_strategy_authorized": False,
    }
