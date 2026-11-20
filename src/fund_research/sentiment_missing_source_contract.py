# 功能概述：为缺证历史 v4 契约归档内容寻址源码并核验列明的语义与运行绑定。
# 主要职责：archive_sources 固定源码原字节；verify_sources 对归档内容重算来源和语义。
# 代码库关系：复用 trusted_model_bytes、目录固定与历史 AST 规范化；供缺证 v4 写入与审计调用。
# 输入输出与副作用：只写调用方指定的本地源码归档；不登记决策、订单、证明或训练样本。
# 运行绑定核验同时识别 CLI 审核过的既有账户连接，核对其只读或写锁模式及数据库路径。
# 静态匹配不能认证全局运行绑定、历史交易、最后持久时序及外部时间，始终不授权执行。

import ast
import hashlib
import importlib
import json
import stat
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from pathlib import Path
from types import CodeType, SimpleNamespace

from . import paired_portfolio_protocol as directories
from . import sentiment_missing_history as history
from . import trusted_model_bytes as artifacts

_SCHEMA = "missing_evidence_source_contract_v4"
_LIVE = "live.py"
_SEMANTIC = history._semantic_digest
_COMPATIBLE_RUNTIME = history._compatible_runtime
_ROOT_METHODS = frozenset(
    {
        "__init__",
        "_initial_policy",
        "_cycle_history",
        "_baseline_predictions",
        "_cycle_strategy_thresholds",
        "_orders",
        "_proven_advice_transaction",
        "_run_shadow",
    }
)
_LIVE_PROJECTION = "5843e447a9bc4716eff9413df37d5b18fe80b42abac862ad4a8a58c60e0cafe1"
_CONTRACT_SHA256 = "f126b7108d39208cb216edadff7840b89e4f0fceb14cdba41ad064796dc314e9"
_EXACT = {
    "collection_dispatch.py": "ca8cbec6fa2b4e20864dc12dd84cfea4060d5336898cdc439f73b6976fd2465b",
    "collection_input_audit.py": "ea09e1254b86168523db436984e2e744fc03f455f459a764754976a1cc5bfccd",
    "terra_handoff.py": "8b72e91c59fe09c300cb759674ef66b975b9f5c1fba98db011f1f764f55f28d4",
    "sentiment_input_registry.py": "f8f9ab958edd3ba64b5211d14e611e9ecec26d884e1c10346b433f1e7414fb15",
    "paired_action_rules.py": "f408bae6018b32c48c0abaa1be75d9c0dfa02291acb5efa06d7f458985e8fccd",
    "sentiment_missing_decision.py": "9860bbec94affa4abf4c067ec12ac6140a05629c76f65faed8121b757c79ce63",
    "local_event_proofs.py": "12a94c00976e2f84eb139013b4368b4283570a1e3a428f5ab910664a80cfbdf6",
    "paired_portfolio_protocol.py": "0ba80f125484acc6daa833193859680fec95a19f40de532eee6c633c8d5ef063",
    "forward.py": "587180ae73d1377bb1321a948082f75c48b334ebe0ed2ddcf81348b05aaa1384",
    "forward_cycle_registry.py": "4922e7f3a371fcfcdd2277ee5f8249daea5c108d834b8ed74da960a71c8310f7",
    "models.py": "5ac92f36be75728128a051d75423b4102339f79c4fb0f64b3c74bb890c83c241",
    "paper.py": "8e4ca1bb1955890e9cf9f38f0385b78a7f186981635afb87b0d8edb5bae88682",
    "sentiment_missing_policy.py": "4df608ab273adafbf4f9f85a84eefd02dc7570914f28baa5564b904d0023ad37",
    "sentiment_missing_apply.py": "6688125dc502af125b8d5b6ae8fbae6976a98c83102fee89d68214c3f9c8ebc3",
}
_LOADED_SOURCE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _self_check():
    """固定静态规则及本进程加载的契约函数；不认证其他运行绑定。"""
    spec = {
        "schema": _SCHEMA,
        "live": _LIVE,
        "methods": sorted(_ROOT_METHODS),
        "projection": _LIVE_PROJECTION,
        "exact": _EXACT,
    }
    digest = hashlib.sha256(
        json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    raw = Path(__file__).read_bytes()
    if digest != _CONTRACT_SHA256 or hashlib.sha256(raw).hexdigest() != _LOADED_SOURCE:
        raise ValueError("source contract changed")
    compiled = compile(raw, __file__, "exec")
    for name in (
        "_self_check",
        "_live_scope",
        "_live_projection",
        "_validate_contents",
        "verify_loaded_bindings",
        "_boundary",
        "archive_sources",
        "verify_sources",
    ):
        matches = [
            item
            for item in compiled.co_consts
            if isinstance(item, CodeType) and item.co_name == name
        ]
        if len(matches) != 1 or getattr(globals()[name], "__code__", None) != matches[0]:
            raise ValueError("source contract loaded implementation changed")


def _live_scope(raw):
    """返回模块 AST 和指定方法的静态 self 调用闭包。"""
    tree = ast.parse(raw, filename=_LIVE)
    classes = [
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "LiveSession"
    ]
    if len(classes) != 1:
        raise ValueError("live class unavailable")
    cls = classes[0]
    definitions = [
        node for node in cls.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    methods = {node.name: node for node in definitions}
    if len(methods) != len(definitions) or not _ROOT_METHODS <= methods.keys():
        raise ValueError("live method identity unavailable")
    selected = set(_ROOT_METHODS)
    selected.update(name for name in methods if name.startswith("__") and name.endswith("__"))
    while True:
        referenced = {
            node.func.attr
            for name in selected
            for node in ast.walk(methods[name])
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "self"
            and node.func.attr in methods
        }
        additions = referenced - selected
        if not additions:
            break
        selected.update(additions)
    return tree, cls, methods, selected


def _live_projection(raw):
    """保留模块全局结构、指定方法及 self 方法静态调用闭包。"""
    tree, cls, _, selected = _live_scope(raw)
    cls.body = [
        node
        for node in cls.body
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name in selected
    ]
    return history._semantic_digest(tree)


def verify_loaded_bindings(session):
    """复核当前必需的本机对象绑定；范围以外仍为 unknown。"""
    try:
        _self_check()
        history._compatible_runtime()
        live = importlib.import_module("fund_research.live")
        paper = importlib.import_module("fund_research.paper")
        models = importlib.import_module("fund_research.models")
        apply = importlib.import_module("fund_research.sentiment_missing_apply")
        decisions = importlib.import_module("fund_research.sentiment_missing_decision")
        policy = importlib.import_module("fund_research.sentiment_missing_policy")
        raw = Path(live.__file__).read_bytes()
        if _live_projection(raw) != _LIVE_PROJECTION or type(session) is not live.LiveSession:
            raise ValueError("live runtime identity unavailable")
        _, _, _, names = _live_scope(raw)
        compiled = compile(raw, live.__file__, "exec")
        classes = [
            item
            for item in compiled.co_consts
            if isinstance(item, CodeType) and item.co_name == "LiveSession"
        ]
        if len(classes) != 1:
            raise ValueError("live runtime class unavailable")
        for name in names:
            candidates = [
                item
                for item in classes[0].co_consts
                if isinstance(item, CodeType) and item.co_name == name
            ]
            actual = getattr(live.LiveSession, name, None)
            descriptor = vars(live.LiveSession).get(name)
            bound = getattr(session, name, None)
            if (
                len(candidates) != 1
                or getattr(actual, "__code__", None) != candidates[0]
                or getattr(actual, "__globals__", None) is not vars(live)
                or (
                    bound is not actual
                    if isinstance(descriptor, staticmethod)
                    else getattr(bound, "__func__", None) is not actual
                )
            ):
                raise ValueError("live runtime method binding changed")
        apply_raw = Path(apply.__file__).read_bytes()
        if hashlib.sha256(apply_raw).hexdigest() != _EXACT["sentiment_missing_apply.py"]:
            raise ValueError("missing application source unavailable")
        apply_compiled = compile(apply_raw, apply.__file__, "exec")
        for name in (
            "_advice",
            "_verify_locked",
            "_transaction",
            "_reconcile_expired_order",
            "apply_missing_decision",
        ):
            candidates = [
                item
                for item in apply_compiled.co_consts
                if isinstance(item, CodeType) and item.co_name == name
            ]
            actual = getattr(apply, name, None)
            if (
                len(candidates) != 1
                or getattr(actual, "__code__", None) != candidates[0]
                or getattr(actual, "__globals__", None) is not vars(apply)
            ):
                raise ValueError("missing application runtime binding changed")
        paper_raw = Path(paper.__file__).read_bytes()
        if hashlib.sha256(paper_raw).hexdigest() != _EXACT["paper.py"]:
            raise ValueError("paper runtime source unavailable")
        paper_code = compile(paper_raw, paper.__file__, "exec")
        paper_classes = [
            item
            for item in paper_code.co_consts
            if isinstance(item, CodeType) and item.co_name == "PaperStore"
        ]
        if len(paper_classes) != 1:
            raise ValueError("paper runtime class unavailable")
        paper_type = type(session.paper)
        existing_connect = None
        if paper_type is not paper.PaperStore:
            cli = importlib.import_module("fund_research.cli")
            cli_raw = Path(cli.__file__).read_bytes()
            cli_tree = ast.parse(cli_raw, filename=cli.__file__)
            outer_nodes = [
                node
                for node in cli_tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "_existing_research_session"
            ]
            if (
                len(outer_nodes) != 1
                or history._semantic_digest(outer_nodes[0])
                != "2a1b6f50945b6ae62a60f51c7cd32be64d2072c3d9b21f33a6b164642c341b9e"
            ):
                raise ValueError("existing session implementation unavailable")
            cli_code = compile(cli_raw, cli.__file__, "exec")
            outers = [
                item
                for item in cli_code.co_consts
                if isinstance(item, CodeType) and item.co_name == "_existing_research_session"
            ]
            classes = (
                [
                    item
                    for item in outers[0].co_consts
                    if isinstance(item, CodeType) and item.co_name == "ExistingPaperStore"
                ]
                if len(outers) == 1
                else []
            )
            if (
                len(classes) != 1
                or paper_type.__bases__ != (paper.PaperStore,)
                or paper_type.__qualname__
                != "_existing_research_session.<locals>.ExistingPaperStore"
                or cli.Path is not Path
                or set(vars(paper_type))
                - {
                    "__module__",
                    "__qualname__",
                    "__doc__",
                    "__init__",
                    "_connect",
                    "__firstlineno__",
                    "__static_attributes__",
                }
                or "_connect" in vars(session.paper)
            ):
                raise ValueError("existing paper type unavailable")
            for name in ("__init__", "_connect"):
                candidates = [
                    item
                    for item in classes[0].co_consts
                    if isinstance(item, CodeType) and item.co_name == name
                ]
                method = vars(paper_type).get(name)
                if (
                    len(candidates) != 1
                    or getattr(method, "__code__", None) != candidates[0]
                    or getattr(method, "__globals__", None) is not vars(cli)
                ):
                    raise ValueError("existing paper method binding changed")
            existing_connect = vars(paper_type)["_connect"]
            closure = dict(
                zip(
                    existing_connect.__code__.co_freevars,
                    (cell.cell_contents for cell in existing_connect.__closure__ or ()),
                )
            )
            sqlite = importlib.import_module("sqlite3")
            if (
                set(closure) != {"paper_write_lock", "sqlite3"}
                or type(closure["paper_write_lock"]) is not bool
                or closure["sqlite3"] is not sqlite
                or sqlite.connect is not importlib.import_module("_sqlite3").connect
                or type(sqlite.connect) is not type(len)
                or sqlite.connect.__name__ != "connect"
                or sqlite.connect.__module__ != "_sqlite3"
            ):
                raise ValueError("existing paper connection mode unavailable")
            expected = Path(session.root) / "paper.sqlite3"
            if Path(session.paper.path).resolve(strict=True) != expected.resolve(strict=True):
                raise ValueError("existing paper path changed")
            try:
                db = existing_connect(session.paper)
                try:
                    actual_path = Path(db.execute("PRAGMA database_list").fetchone()[2])
                    if (
                        actual_path.resolve(strict=True) != expected.resolve(strict=True)
                        or actual_path.stat().st_ino != expected.stat().st_ino
                        or actual_path.stat().st_dev != expected.stat().st_dev
                    ):
                        raise ValueError("existing paper database changed")
                finally:
                    db.close()
            except sqlite.Error as exc:
                raise ValueError("existing paper database unavailable") from exc
        for name in (
            "_connect",
            "_load",
            "_save",
            "_record_advice_batch_tx",
            "find_order_by_request",
            "_resolve_advice_tx",
            "_submit_order_tx",
        ):
            candidates = [
                item
                for item in paper_classes[0].co_consts
                if isinstance(item, CodeType) and item.co_name == name
            ]
            actual = getattr(paper.PaperStore, name, None)
            descriptor = vars(paper.PaperStore).get(name)
            bound = getattr(session.paper, name, None)
            if (
                len(candidates) != 1
                or getattr(actual, "__code__", None) != candidates[0]
                or getattr(actual, "__globals__", None) is not vars(paper)
                or (
                    bound is not actual
                    if isinstance(descriptor, staticmethod)
                    else getattr(bound, "__func__", None)
                    is not (existing_connect if name == "_connect" and existing_connect else actual)
                )
            ):
                raise ValueError("paper runtime method binding changed")
        for name in ("_day", "_offset", "_session", "_close", "_instant"):
            candidates = [
                item
                for item in paper_code.co_consts
                if isinstance(item, CodeType) and item.co_name == name
            ]
            actual = getattr(paper, name, None)
            if (
                len(candidates) != 1
                or getattr(actual, "__code__", None) != candidates[0]
                or getattr(actual, "__globals__", None) is not vars(paper)
            ):
                raise ValueError("paper runtime rule binding changed")
        expected_context = Context(prec=28, rounding=ROUND_HALF_EVEN)
        if (
            paper.Decimal is not Decimal
            or paper.D is not Decimal
            or paper.localcontext is not localcontext
            or not isinstance(paper.ALLOCATION_CONTEXT, Context)
            or any(
                getattr(paper.ALLOCATION_CONTEXT, name) != getattr(expected_context, name)
                for name in ("prec", "rounding", "Emin", "Emax", "capitals", "clamp", "traps")
            )
        ):
            raise ValueError("paper allocation context changed")
        if (
            apply.cycles is not importlib.import_module("fund_research.forward_cycle_registry")
            or apply.directories is not directories
            or apply.inputs is not importlib.import_module("fund_research.sentiment_input_registry")
            or apply.missing is not decisions
            or apply.policies is not policy
            or apply.Forecast is not models.Forecast
            or apply.AdviceIntent is not paper.AdviceIntent
            or apply._instant is not paper._instant
        ):
            raise ValueError("missing application global binding changed")
        if decisions._decision_source()["live.py"] != hashlib.sha256(raw).hexdigest():
            raise ValueError("missing decision runtime source changed")
        return _boundary(runtime_binding_scope="matched_for_listed_functions_and_globals")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, SyntaxError) as exc:
        return _boundary(
            runtime_binding_scope="unknown", reason="runtime_binding_unavailable", detail=str(exc)
        )


def _validate_contents(contents):
    _self_check()
    if (
        history._semantic_digest is not _SEMANTIC
        or history._compatible_runtime is not _COMPATIBLE_RUNTIME
    ):
        raise ValueError("semantic verifier binding unavailable")
    history._compatible_runtime()
    if set(contents) != set(_EXACT) | {_LIVE}:
        raise ValueError("source set unavailable")
    if any(hashlib.sha256(contents[name]).hexdigest() != digest for name, digest in _EXACT.items()):
        raise ValueError("exact dependency source unavailable")
    if _live_projection(contents[_LIVE]) != _LIVE_PROJECTION:
        raise ValueError("live semantic projection unavailable")


def _boundary(**fields):
    return {
        "status": "unknown",
        **fields,
        "scope": "static_source_contract_only",
        "global_binding_authentication": "unknown",
        "runtime_dependency_authentication": "unknown",
        "historical_event_authentication": "unknown",
        "independent_time_authentication": "unknown",
        "execution_authorized": False,
    }


def archive_sources(source_root, archive_root):
    """归档固定集合的原字节；成功仅说明本轮静态源码匹配。"""
    try:
        source, archive = (
            Path(source_root).resolve(strict=True),
            Path(archive_root).resolve(strict=True),
        )
        if not source.is_dir() or not archive.is_dir() or source == archive:
            raise ValueError("distinct existing source and archive directories required")
        source_namespace = SimpleNamespace(root=source)
        archive_namespace = SimpleNamespace(root=archive)
        with (
            directories._pinned_root(source_namespace) as check_source,
            directories._pinned_root(archive_namespace) as check_archive,
        ):
            contents = {}
            for name in sorted(set(_EXACT) | {_LIVE}):
                path = source / name
                if (
                    not stat.S_ISREG(path.lstat().st_mode)
                    or path.resolve(strict=True).parent != source
                ):
                    raise ValueError("source file identity unavailable")
                contents[name] = path.read_bytes()
            _validate_contents(contents)
            files = {name: artifacts.put_bytes(archive, raw) for name, raw in contents.items()}
            if any((source / name).read_bytes() != raw for name, raw in contents.items()):
                raise ValueError("source changed during archive")
            check_source()
            check_archive()
            manifest = {
                "schema": _SCHEMA,
                "files": files,
                "live_projection_sha256": _LIVE_PROJECTION,
            }
            verified = verify_sources(archive, manifest)
            if verified.get("static_source_scope") != "matched":
                raise ValueError("archived source verification unavailable")
            return _boundary(static_source_scope="matched", manifest=manifest)
    except (OSError, ValueError, TypeError, KeyError, SyntaxError) as exc:
        return _boundary(
            static_source_scope="unknown", reason="source_archive_unavailable", detail=str(exc)
        )


def verify_sources(archive_root, manifest):
    """独立读取归档字节并验证静态范围；不执行归档中的任何源码。"""
    try:
        if (
            not isinstance(manifest, dict)
            or set(manifest) != {"schema", "files", "live_projection_sha256"}
            or manifest["schema"] != _SCHEMA
            or manifest["live_projection_sha256"] != _LIVE_PROJECTION
            or not isinstance(manifest["files"], dict)
            or set(manifest["files"]) != set(_EXACT) | {_LIVE}
        ):
            raise ValueError("source manifest unavailable")
        archive = Path(archive_root).resolve(strict=True)
        with directories._pinned_root(SimpleNamespace(root=archive)) as check:
            contents = {
                name: artifacts.read_bytes(archive, digest)
                for name, digest in manifest["files"].items()
            }
            _validate_contents(contents)
            check()
        return _boundary(static_source_scope="matched", reason="runtime_global_binding_unverified")
    except (OSError, ValueError, TypeError, KeyError, SyntaxError) as exc:
        return _boundary(
            static_source_scope="unknown", reason="source_verification_unavailable", detail=str(exc)
        )
