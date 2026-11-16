"""离线保存逐买入订单的不可变日度反馈快照。

refresh 在 PaperStore 的 SQLite 写事务内读取时钟和账户状态，调用 lot_feedback，
按账户、买入订单和估值日追加版本；相同输入和计算结果复用既有版本。输入、结果、
真实采集时刻及三个模块导入时的磁盘文件联合 SHA256 都保存在同一事务中。
运行期文件变化会拒绝写入；部署时应在源码稳定后启动进程并加载依赖。
调用方提供净值、来源元数据和事件覆盖声明，负责其真实性；source 与其他输入一起冻结并参与指纹。
read_account_snapshots 在只读事务返回账户与快照，可选返回同账户请求；list_snapshots 提供兼容列表接口。
受控的 _refresh_snapshot 和 _read_account_snapshots 也供影子卖出反馈复用；表名和
身份列仅从固定映射选择，两类快照保存在各自的表中。
"""

import hashlib
import json
import sqlite3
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


_SNAPSHOT_TABLES = {
    "buy": ("daily_supervision", "buy_order_id"),
    "shadow_sell": ("shadow_sell_supervision", "initial_holding_id"),
}


def _refresh_snapshot(
    kind,
    store,
    account_id,
    identity,
    valuation_date,
    nav,
    coverage,
    source,
    calculate,
    method_hash,
    loaded_method,
    transaction_guard=None,
):
    """在写锁内读取当前账本和时钟，返回已有或新增的版本记录。"""
    if transaction_guard is not None and kind != "shadow_sell":
        raise ValueError("transaction guard restricted to shadow sell")
    day = _day(valuation_date).isoformat()
    # 固定调用方输入，避免等待写锁期间对象发生变化。
    nav, coverage, source = json.loads(_json([nav, coverage, source]))
    with closing(store._connect()) as db:
        db.execute("BEGIN IMMEDIATE")
        if kind == "shadow_sell":
            try:
                marker = db.execute("SELECT value FROM shadow_meta WHERE key='kind'").fetchone()
            except sqlite3.Error as exc:
                raise ValueError("dedicated shadow database required") from exc
            if marker != ("shadow-v1",):
                raise ValueError("dedicated shadow database required")
        captured_at = _instant(store.clock()).isoformat()
        state = store._load(db, account_id)
        guard_identity = None
        if transaction_guard is not None:
            guard_identity = json.loads(_json(transaction_guard(db, state)))
        method = method_hash()
        if method != loaded_method:
            raise RuntimeError("calculation source changed; reload modules before refresh")
        output = calculate(state, identity, captured_at, day, nav, coverage)
        table, key = _SNAPSHOT_TABLES[kind]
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
        if transaction_guard is not None:
            content["guard_identity"] = guard_identity
        fingerprint = hashlib.sha256(_json(content).encode("utf-8")).hexdigest()
        db.execute(f"""CREATE TABLE IF NOT EXISTS {table} (
            account_id TEXT NOT NULL, {key} TEXT NOT NULL, valuation_date TEXT NOT NULL,
            version INTEGER NOT NULL, fingerprint TEXT NOT NULL, captured_at TEXT NOT NULL,
            method_sha256 TEXT NOT NULL, input_json TEXT NOT NULL, result_json TEXT NOT NULL,
            PRIMARY KEY(account_id, {key}, valuation_date, version))""")
        row = db.execute(
            f"""SELECT version, fingerprint, captured_at, method_sha256, input_json, result_json
            FROM {table} WHERE account_id=? AND {key}=? AND valuation_date=?
            ORDER BY version DESC LIMIT 1""",
            (account_id, identity, day),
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
        if transaction_guard is not None:
            inputs["guard_identity"] = guard_identity
        db.execute(
            f"INSERT INTO {table} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                account_id,
                identity,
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


def refresh(store, account_id, buy_order_id, valuation_date, nav, coverage, source=None):
    """保存买入批次快照，来源元数据由调用方核验。"""
    return _refresh_snapshot(
        "buy",
        store,
        account_id,
        buy_order_id,
        valuation_date,
        nav,
        coverage,
        source,
        feedback_module.lot_feedback,
        _method_hash,
        _LOADED_METHOD_SHA256,
    )


def verify_source(source):
    """只读核验来源文件 SHA256；结果区分缺失、无效和内容不符。"""
    if source is None:
        return "missing"
    if not isinstance(source, dict):
        return "invalid"
    path, digest = source.get("path"), source.get("sha256")
    if (
        not isinstance(path, str)
        or not path.strip()
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        return "invalid"
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return "missing"
    return "verified" if hashlib.sha256(raw).hexdigest() == digest else "hash_mismatch"


def verify_snapshot(kind, item, account_id):
    """复算单条快照并核对当前方法及完整指纹；不修改账本。"""
    try:
        if kind == "buy":
            calculate, method, loaded, identity_key = (
                feedback_module.lot_feedback,
                _method_hash,
                _LOADED_METHOD_SHA256,
                "buy_order_id",
            )
        elif kind == "shadow_sell":
            from . import shadow_sell_supervision as sell

            calculate, method, loaded, identity_key = (
                sell.feedback_module.sell_feedback,
                sell._method_hash,
                sell._LOADED_METHOD_SHA256,
                "initial_holding_id",
            )
        else:
            raise ValueError("unsupported supervision kind")
        if item.get("read_error"):
            raise ValueError(item["read_error"])
        if item["method_sha256"] != loaded or method() != loaded:
            raise ValueError("method version unavailable")
        inputs, result = item["inputs"], item["result"]
        identity, valuation = result[identity_key], result["valuation_date"]
        if (
            result["account_id"] != account_id
            or inputs["state"]["account_id"] != account_id
            or _instant(result["snapshot_at"]) != _instant(item["captured_at"])
            or item.get("record_identity", identity) != identity
            or item.get("record_valuation_date", valuation) != valuation
        ):
            raise ValueError("snapshot identity mismatch")
        guard = inputs.get("guard_identity")
        if kind == "shadow_sell":
            if (
                not isinstance(guard, dict)
                or guard.get("algorithm") != "sha256-canonical-json-v1"
                or guard.get("scenario_id") != account_id
                or guard.get("initial_holding_id") != identity
                or not isinstance(guard.get("sha256"), str)
                or len(guard["sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in guard["sha256"])
            ):
                raise ValueError("verified identity guard unavailable")
        computed = calculate(
            inputs["state"],
            identity,
            item["captured_at"],
            valuation,
            inputs["nav"],
            inputs["coverage"],
        )
        if _json(computed) != _json(result):
            raise ValueError("snapshot result mismatch")
        comparable = dict(computed)
        comparable.pop("snapshot_at", None)
        content = dict(
            state=inputs["state"],
            nav=inputs["nav"],
            coverage=inputs["coverage"],
            method_sha256=loaded,
            result=comparable,
        )
        if "source" in inputs:
            content["source"] = inputs["source"]
        if "guard_identity" in inputs:
            content["guard_identity"] = guard
        if hashlib.sha256(_json(content).encode("utf-8")).hexdigest() != item["fingerprint"]:
            raise ValueError("snapshot fingerprint mismatch")
        return {"verified": True, "reason": None}
    except Exception as exc:
        return {"verified": False, "reason": f"{type(exc).__name__}: {exc}"}


def _read_account_snapshots(
    kind, path, account_id, *, tolerate_invalid=False, include_requests=False
):
    """在同一只读事务中返回账户状态和全部快照版本。"""
    try:
        uri = Path(path).resolve(strict=True).as_uri() + "?mode=ro"
    except OSError as exc:
        raise ValueError("existing paper account database required") from exc
    try:
        with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as db:
            db.execute("BEGIN")
            table, key = _SNAPSHOT_TABLES[kind]
            if kind == "shadow_sell":
                marker = db.execute("SELECT value FROM shadow_meta WHERE key='kind'").fetchone()
                if marker != ("shadow-v1",):
                    raise ValueError("dedicated shadow database required")
            account = db.execute("SELECT state FROM accounts WHERE id=?", (account_id,)).fetchone()
            if account is None:
                raise ValueError("unknown account")
            state = json.loads(account[0])
            view = {"state": state, "snapshots": []}
            if include_requests:
                requests = db.execute(
                    "SELECT request, payload, order_id FROM requests WHERE account=? ORDER BY request",
                    (account_id,),
                ).fetchall()
                view["requests"] = [
                    dict(request=request, payload=json.loads(payload), order_id=order_id)
                    for request, payload, order_id in requests
                ]
            exists = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
            ).fetchone()
            if not exists:
                db.commit()
                return view
            rows = db.execute(
                f"""SELECT {key}, valuation_date, version, fingerprint, captured_at, method_sha256, input_json, result_json
                FROM {table} WHERE account_id=?
                ORDER BY {key}, valuation_date, version""",
                (account_id,),
            ).fetchall()
            result = []
            for (
                identity,
                valuation,
                version,
                fingerprint,
                captured,
                method,
                input_json,
                result_json,
            ) in rows:
                try:
                    inputs, output = json.loads(input_json), json.loads(result_json)
                    item = dict(
                        version=version,
                        fingerprint=fingerprint,
                        captured_at=captured,
                        method_sha256=method,
                        inputs=inputs,
                        result=output,
                        created=False,
                    )
                except (TypeError, ValueError) as exc:
                    if not tolerate_invalid:
                        raise
                    item = dict(
                        version=version,
                        fingerprint=fingerprint,
                        captured_at=captured,
                        method_sha256=method,
                        inputs={},
                        result={},
                        created=False,
                        read_error=f"invalid snapshot JSON: {exc}",
                    )
                if tolerate_invalid:
                    item.update(record_identity=identity, record_valuation_date=valuation)
                result.append(item)
            db.commit()
            view["snapshots"] = result
            return view
    except sqlite3.Error as exc:
        raise ValueError("invalid paper account database") from exc


def read_account_snapshots(path, account_id, *, include_requests=False):
    """在同一只读事务中读取账户、买入快照及可选请求。"""
    return _read_account_snapshots("buy", path, account_id, include_requests=include_requests)


def list_snapshots(path, account_id):
    """返回指定账户全部快照；沿用旧列表接口。"""
    return read_account_snapshots(path, account_id)["snapshots"]
