"""在调用者控制的现有目录中保存和读取内容寻址的模型字节。

put_bytes 使用目录描述符、独占临时文件、fsync 和原子硬链接发布 SHA256 文件；
read_bytes 一次读取文件并校验内容哈希。调用方须控制目录及其全部祖先路径，身份
格式严格限制为小写 SHA256。两函数只处理字节，不反序列化，也不认证 Ledger。
SHA256 检查内容一致性，不能证明不可信 pickle 安全；调用方须先验证可信登记。
"""

import hashlib
import os
import re
import stat
import uuid
from contextlib import closing
from pathlib import Path

_HAS_DIRFD = all(fn in getattr(os, "supports_dir_fd", ()) for fn in (os.open, os.link, os.unlink))
_HAS_LINK_NOFOLLOW = os.link in getattr(os, "supports_follow_symlinks", ())


def _directory(root):
    if (
        any(not hasattr(os, name) for name in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK"))
        or not _HAS_DIRFD
        or not _HAS_LINK_NOFOLLOW
    ):
        raise OSError("required directory descriptor APIs unavailable")
    path = Path(root)
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)


def _name(digest):
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("invalid model sha256")
    return digest + ".bin"


def _read_at(directory, name):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("model artifact must be a regular file")
        handle = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with closing(handle):
        return handle.read()


def read_bytes(root, digest):
    """从受控目录读取一次字节，并核验同一字节串的 SHA256。"""
    name = _name(digest)
    directory = _directory(root)
    try:
        data = _read_at(directory, name)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("model artifact sha256 mismatch")
        return data
    finally:
        os.close(directory)


def put_bytes(root, data):
    """原子发布字节并返回 SHA256；同内容并发写入复用已有文件。"""
    if not isinstance(data, bytes) or not data:
        raise ValueError("nonempty model bytes required")
    digest = hashlib.sha256(data).hexdigest()
    name = _name(digest)
    temporary = ".pending-" + uuid.uuid4().hex
    directory = _directory(root)
    created = False
    try:
        fd = os.open(
            temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory
        )
        created = True
        try:
            handle = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with closing(handle):
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(
                temporary, name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False
            )
        except FileExistsError:
            if hashlib.sha256(_read_at(directory, name)).hexdigest() != digest:
                raise ValueError("existing model artifact sha256 mismatch")
        os.unlink(temporary, dir_fd=directory)
        created = False
        os.fsync(directory)
        return digest
    finally:
        try:
            if created:
                try:
                    os.unlink(temporary, dir_fd=directory)
                except FileNotFoundError:
                    pass
        finally:
            os.close(directory)
