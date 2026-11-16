"""从可信本地 Ledger 加载已登记的开发模型；调用方控制账本和模型目录。"""

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import (
    paired_portfolio_protocol,
    trade_candidate_fit_live,
    trade_candidate_live,
    trade_candidate_selection,
    trade_learning,
    trade_research,
    trusted_model_bytes,
)
from . import trade_model_publish as publication
from .paper import _instant


def _source_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


_LOADED_SOURCE = _source_hash()


def load_live_candidate(live_session, policy):
    """核验最新登记与当前研究证据后加载同一份字节，返回开发模型。"""
    policy = json.loads(trade_research._canonical(policy))
    with live_session.lock:
        with (
            live_session.ledger.lock,
            paired_portfolio_protocol._pinned_root(live_session.ledger) as check_ledger,
            paired_portfolio_protocol._pinned_root(
                SimpleNamespace(root=live_session.root / "trade-models")
            ) as check_model,
        ):
            now = _instant(live_session.clock())
            records = live_session.ledger._read(publication._NAME)
            if not records:
                raise ValueError("model registry empty")
            ids, events = set(), set()
            for item in records:
                publication._validate_registry_item(item, now)
                if item["model_id"] in ids or item["event_id"] in events:
                    raise ValueError("duplicate registry identity")
                ids.add(item["model_id"])
                events.add(item["event_id"])
            item = records[-1]
            receipt = publication._read_receipts(live_session.ledger, records, now).get(
                item["event_id"]
            )
            if receipt is None:
                raise ValueError("model persistence timing unverified")
            ident, manifest = item["identity"], item["manifest"]
            root = Path(publication.__file__).resolve().parents[2]
            if (
                _source_hash() != _LOADED_SOURCE
                or publication._publisher_hash() != publication._LOADED_PUBLISHER_SHA256
                or ident["publisher_sha256"] != publication._LOADED_PUBLISHER_SHA256
                or trade_candidate_fit_live._fit_source_hash()
                != trade_candidate_fit_live._LOADED_FIT_SHA256
                or ident["fit_source_sha256"] != trade_candidate_fit_live._LOADED_FIT_SHA256
                or ident["environment"] != publication._environment()
                or ident["dependency_lock_sha256"]
                != hashlib.sha256((root / "uv.lock").read_bytes()).hexdigest()
                or ident["policy_sha256"] != trade_research._digest(policy)
            ):
                raise ValueError("model source, environment or policy changed")
            run, events, payload, checked = trade_candidate_live._freeze(
                live_session, ident["research_run_id"]
            )
            plan = trade_candidate_selection.plan_candidate(run, policy, payload, events)
            if (
                run["event_id"] != ident["research_event_id"]
                or run["attempt"] != ident["research_attempt"]
                or plan["selected"] != ident["candidate"]
                or plan["selected"] == "baseline"
                or checked < now
            ):
                raise ValueError("research selection changed")
            protocol = run["identity"]["protocol"]
            prepared = trade_learning.prepare_trade_learning(
                payload,
                n_splits=protocol["n_splits"],
                min_train_samples=protocol["min_train_samples"],
            )
            cases = [
                dict(
                    account_id=r["account_id"],
                    buy_order_id=r["buy_order_id"],
                    target_nav_date=r["target_nav_date"],
                    label=r["label"],
                    label_available_at=r["label_available_at"],
                )
                for r in prepared["samples"]
            ]
            expected = dict(
                evaluation_mode="development_only",
                status="provisional",
                candidate=plan["selected"],
                cutoff=manifest["cutoff"],
                input_sha256=prepared["input_sha256"],
                split_sha256=prepared["split_sha256"],
                feature_sha256=publication._feature_hash(prepared["samples"], plan["selected"]),
                target="positive_final_net_profit_among_completed_nonzero_cases",
                classes=[0, 1],
                cases=cases,
                excluded=prepared["excluded"],
            )
            if (
                prepared["status"] != "ready"
                or manifest != expected
                or _instant(manifest["cutoff"]) < _instant(payload["generated_at"])
            ):
                raise ValueError("training manifest mismatch")
            frozen_digest = trade_research._digest(dict(run=run, events=events, payload=payload))

            def revalidate_dependencies():
                check_ledger()
                check_model()
                current_records = live_session.ledger._read(publication._NAME)
                current_at = _instant(live_session.clock())
                if current_at < checked or current_records != records:
                    raise ValueError("model registry or clock changed")
                current_receipt = publication._read_receipts(
                    live_session.ledger, current_records, current_at
                ).get(item["event_id"])
                if current_receipt != receipt:
                    raise ValueError("model receipt changed")
                if (
                    _source_hash() != _LOADED_SOURCE
                    or publication._publisher_hash() != publication._LOADED_PUBLISHER_SHA256
                    or trade_candidate_fit_live._fit_source_hash()
                    != trade_candidate_fit_live._LOADED_FIT_SHA256
                    or ident["environment"] != publication._environment()
                    or ident["dependency_lock_sha256"]
                    != hashlib.sha256((root / "uv.lock").read_bytes()).hexdigest()
                ):
                    raise ValueError("model source or environment changed")
                current_run, current_events, current_payload, current_checked = (
                    trade_candidate_live._freeze(live_session, ident["research_run_id"])
                )
                if (
                    current_checked < current_at
                    or trade_research._digest(
                        dict(run=current_run, events=current_events, payload=current_payload)
                    )
                    != frozen_digest
                ):
                    raise ValueError("model research dependencies changed")
                current_plan = trade_candidate_selection.plan_candidate(
                    current_run, policy, current_payload, current_events
                )
                if current_plan != plan:
                    raise ValueError("model selection changed")
                check_ledger()
                check_model()
                return current_checked

            data = trusted_model_bytes.read_bytes(
                live_session.root / "trade-models", item["model_sha256"]
            )
            checked = revalidate_dependencies()
            # joblib 可执行代码；仅接收受调用方控制并经账本认证的字节。
            model = joblib.load(io.BytesIO(data))
            expected_steps = (
                [
                    ("imputer", SimpleImputer),
                    ("scaler", StandardScaler),
                    ("classifier", LogisticRegression),
                ]
                if ident["candidate"] == "numeric_logistic"
                else [("text", TfidfVectorizer), ("classifier", LogisticRegression)]
            )
            if (
                type(model) is not Pipeline
                or len(model.steps) != len(expected_steps)
                or any(
                    name != wanted or type(obj) is not cls
                    for (name, obj), (wanted, cls) in zip(model.steps, expected_steps, strict=True)
                )
                or list(model.classes_) != [0, 1]
            ):
                raise ValueError("invalid model structure")
            check_ledger()
            check_model()
            if (
                trusted_model_bytes.read_bytes(
                    live_session.root / "trade-models", item["model_sha256"]
                )
                != data
            ):
                raise ValueError("model bytes changed during loading")
            checked = revalidate_dependencies()
            return dict(
                status="provisional",
                evaluation_mode="development_only",
                model=model,
                registry=item,
                durability_receipt=receipt,
                checked_at=checked.isoformat(),
            )
