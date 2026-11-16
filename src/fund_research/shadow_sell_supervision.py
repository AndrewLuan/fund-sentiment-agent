"""离线记录影子初始持仓的版本化卖出反馈。

refresh 调用 shadow_sell_feedback，并复用 daily_supervision 的写锁、时钟、指纹及版本
事务；来源、净值和覆盖声明由调用者提供。方法指纹绑定本模块、共同存储、反馈和
paper 源码。read_account_snapshots 和 list_snapshots 复用只读事务，要求影子库标记。
该入口不生成买单、最终收益或提醒。
"""

import hashlib
from pathlib import Path

from . import daily_supervision as storage
from . import paper as paper_module
from . import shadow_sell_feedback as feedback_module


def _method_hash():
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        Path(storage.__file__),
        Path(feedback_module.__file__),
        Path(paper_module.__file__),
    ):
        data = path.read_bytes()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


_LOADED_METHOD_SHA256 = _method_hash()


def refresh(
    store,
    account_id,
    initial_holding_id,
    valuation_date,
    nav,
    coverage,
    source=None,
    *,
    transaction_guard=None,
):
    """读取写锁内状态并追加或复用影子卖出反馈。"""
    return storage._refresh_snapshot(
        "shadow_sell",
        store,
        account_id,
        initial_holding_id,
        valuation_date,
        nav,
        coverage,
        source,
        feedback_module.sell_feedback,
        _method_hash,
        _LOADED_METHOD_SHA256,
        transaction_guard=transaction_guard,
    )


def read_account_snapshots(path, account_id):
    """从同一只读事务读取影子账户及卖出快照。"""
    return storage._read_account_snapshots("shadow_sell", path, account_id)


def list_snapshots(path, account_id):
    """返回影子账户的卖出快照列表。"""
    return read_account_snapshots(path, account_id)["snapshots"]
