"""将公告采集交接逐次写入调用方控制的既有目录。

每次调用生成独立 JSON；原始 bytes 以 base64 保存并校验 SHA256。文件先 fsync，
再以独占硬链接发布并 fsync 目录；FileLock 协调遵守相同目录锁的进程。调用方
负责可信目录、全部祖先路径与长期保存，写入本身不认证来源内容或观察时刻。
目录 fsync 失败时已发布文件可能存在，sink_failed 表示持久化状态未知；重试
会生成新的独立记录，原件不去重。
"""

import base64
import hashlib
import json
import os
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock


def capture_sink(directory):
    """返回供 discover 使用的同步 sink；调用成功后文件和目录已 fsync。"""
    root = Path(directory)
    if not root.is_dir():
        raise ValueError("existing capture directory required")

    def save(record):
        item = deepcopy(record)
        response = item.get("fetch", {}).get("result")
        if response is not None:
            raw = response.pop("raw_bytes", None)
            if not isinstance(raw, bytes):
                raise ValueError("raw response bytes required")
            digest = hashlib.sha256(raw).hexdigest()
            if response.get("sha256") != digest:
                raise ValueError("raw response hash mismatch")
            response["raw_base64"] = base64.b64encode(raw).decode("ascii")
        envelope = dict(
            schema="official_capture_v1",
            captured_at=datetime.now(timezone.utc).isoformat(),
            record=item,
        )
        payload = json.dumps(
            envelope, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")
        identity = uuid.uuid4().hex
        pending, final = root / f".pending-{identity}", root / f"capture-{identity}.json"
        created = False
        with FileLock(str(root / ".capture.lock"), timeout=10):
            try:
                fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                created = True
                try:
                    handle = os.fdopen(fd, "wb")
                except BaseException:
                    os.close(fd)
                    raise
                with handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.link(pending, final)
                os.unlink(pending)
                created = False
                dir_fd = os.open(root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            finally:
                if created:
                    try:
                        os.unlink(pending)
                    except FileNotFoundError:
                        pass
        return final

    return save
