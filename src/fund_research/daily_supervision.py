"""离线保存逐买入订单的不可变日度反馈快照。

refresh 在 PaperStore 的 SQLite 写事务内读取时钟和账户状态，调用 lot_feedback，
按账户、买入订单和估值日追加版本；相同输入和计算结果复用既有版本。输入、结果、
真实采集时刻及三个模块导入时的磁盘文件联合 SHA256 都保存在同一事务中。
运行期文件变化会拒绝写入；部署时应在源码稳定后启动进程并加载依赖。
调用方提供净值、来源元数据和事件覆盖声明，负责其真实性；source 与其他输入一起冻结并参与指纹。
read_account_snapshots 在只读事务返回账户与快照，list_snapshots 提供兼容列表接口。
"""

import hashlib
import json
from contextlib import closing
from pathlib import Path

from . import lot_feedback as feedback_module
from . import paper as paper_module
from .paper import _day, _instant


def _json(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def _method_hash():
    digest = hashlib.sha256()
    for path in (Path(__file__), Path(feedback_module.__file__), Path(paper_module.__file__)):
        data = path.read_bytes()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


_LOADED_METHOD_SHA256 = _method_hash()


def refresh(store, account_id, buy_order_id, valuation_date, nav, coverage, source=None):
    """在写锁内读取当前账本和时钟，返回已有或新增的版本记录。"""
    day = _day(valuation_date).isoformat()
    # 固定调用方输入，避免等待写锁期间对象发生变化。
    nav, coverage, source = json.loads(_json([nav, coverage, source]))
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        captured_at = _instant(store.clock()).isoformat()
        state = store._load(db, account_id)
        method = _method_hash()
        if method != _LOADED_METHOD_SHA256:
            raise RuntimeError("calculation source changed; reload modules before refresh")
        output = feedback_module.lot_feedback(state, buy_order_id, captured_at, day, nav, coverage)
        comparable = dict(output)
        comparable.pop("snapshot_at", None)
        content = dict(
            state=state,
            nav=nav,
            coverage=coverage,
            source=source,
            method_sha256=method,
            result=comparable,
        )
        fingerprint = hashlib.sha256(_json(content).encode("utf-8")).hexdigest()
        db.execute("""CREATE TABLE IF NOT EXISTS daily_supervision (
            account_id TEXT NOT NULL, buy_order_id TEXT NOT NULL, valuation_date TEXT NOT NULL,
            version INTEGER NOT NULL, fingerprint TEXT NOT NULL, captured_at TEXT NOT NULL,
            method_sha256 TEXT NOT NULL, input_json TEXT NOT NULL, result_json TEXT NOT NULL,
            PRIMARY KEY(account_id, buy_order_id, valuation_date, version))""")
        row = db.execute(
            """SELECT version, fingerprint, captured_at, method_sha256, input_json, result_json
            FROM daily_supervision WHERE account_id=? AND buy_order_id=? AND valuation_date=?
            ORDER BY version DESC LIMIT 1""",
            (account_id, buy_order_id, day),
        ).fetchone()
        if row and row[1] == fingerprint:
            db.commit()
            return dict(
                version=row[0],
                fingerprint=row[1],
                captured_at=row[2],
                method_sha256=row[3],
                inputs=json.loads(row[4]),
                result=json.loads(row[5]),
                created=False,
            )
        version = row[0] + 1 if row else 1
        inputs = dict(state=state, nav=nav, coverage=coverage, source=source)
        db.execute(
            "INSERT INTO daily_supervision VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                account_id,
                buy_order_id,
                day,
                version,
                fingerprint,
                captured_at,
                method,
                _json(inputs),
                _json(output),
            ),
        )
        db.commit()
        return dict(
            version=version,
            fingerprint=fingerprint,
            captured_at=captured_at,
            method_sha256=method,
            inputs=inputs,
            result=output,
            created=True,
        )


def read_account_snapshots(path, account_id):
    """在同一只读事务中返回账户状态和全部快照版本。"""
    try:
        uri = Path(path).resolve(strict=True).as_uri() + "?mode=ro"
    except OSError as exc:
        raise ValueError("existing paper account database required") from exc
    import sqlite3

    try:
        with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as db:
            db.execute("BEGIN")
            account = db.execute("SELECT state FROM accounts WHERE id=?", (account_id,)).fetchone()
            if account is None:
                raise ValueError("unknown account")
            state = json.loads(account[0])
            exists = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='daily_supervision'"
            ).fetchone()
            if not exists:
                db.commit()
                return {"state": state, "snapshots": []}
            rows = db.execute(
                """SELECT version, fingerprint, captured_at, method_sha256, input_json, result_json
                FROM daily_supervision WHERE account_id=?
                ORDER BY buy_order_id, valuation_date, version""",
                (account_id,),
            ).fetchall()
            result = [
                dict(
                    version=row[0],
                    fingerprint=row[1],
                    captured_at=row[2],
                    method_sha256=row[3],
                    inputs=json.loads(row[4]),
                    result=json.loads(row[5]),
                    created=False,
                )
                for row in rows
            ]
            db.commit()
            return {"state": state, "snapshots": result}
    except sqlite3.Error as exc:
        raise ValueError("invalid paper account database") from exc


def list_snapshots(path, account_id):
    """返回指定账户全部快照；沿用旧列表接口。"""
    return read_account_snapshots(path, account_id)["snapshots"]
