# 本工具按两份经核验的 Git 归档原地更新 Dot 源码，供部署和恢复流程调用。
# load_archive 核验提交号、归档摘要和 ROOTS 中的受管路径，read_existing 检查盘上基线。
# main 的 check 模式只读。apply 和 recover 逐文件替换或删除，再同步目录并回读目标版本。
# recover 接受处于这两版中任一状态的文件，适用于部署中断后继续安装或调换归档回滚。
"""Apply two trusted Git archives in place, without touching runtime data or Git refs."""

import argparse
import hashlib
import os
import re
import stat
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

ROOTS = {
    ".agents",
    ".github",
    ".gitignore",
    "AGENTS.md",
    "README.md",
    "autoresearch",
    "config",
    "docs",
    "pyproject.toml",
    "src",
    "tests",
    "tools",
    "uv.lock",
}


def load_archive(path, digest, commit):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"{path}: SHA256 mismatch")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:*") as archive:
            if (
                not re.fullmatch("[0-9a-f]{40}", commit)
                or archive.pax_headers.get("comment") != commit
            ):
                raise ValueError(f"{path}: git archive commit mismatch")
            files = {}
            for entry in archive:
                key = PurePosixPath(entry.name)
                if (
                    not key.parts
                    or key.is_absolute()
                    or key.parts[0] not in ROOTS
                    or any(p in {"..", ".git"} for p in key.parts)
                ):
                    raise ValueError(f"unexpected archive path: {entry.name}")
                if entry.isdir():
                    continue
                if not entry.isreg() or key in files or entry.mode & 0o111:
                    raise ValueError(f"unsupported entry (review before deployment): {key}")
                files[key] = archive.extractfile(entry).read()
            if not {"AGENTS.md", "pyproject.toml", "uv.lock"} <= {str(k) for k in files}:
                raise ValueError("incomplete project archive")
            return files


def read_existing(root, key):
    p = root / key
    for ancestor in p.parents:
        if ancestor == root:
            break
        if ancestor.is_symlink() or (ancestor.exists() and not ancestor.is_dir()):
            raise ValueError(f"unsafe parent: {ancestor}")
    if p.is_symlink() or (p.exists() and not p.is_file()):
        raise ValueError(f"not a regular file: {key}")
    return p.read_bytes() if p.exists() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "apply", "recover"])
    parser.add_argument("root", type=Path)
    for name in ("old", "new"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"{name}_sha256")
        parser.add_argument(f"{name}_commit")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if (root / ".git").exists() or not root.is_dir():
        parser.error("expected the existing unpacked Dot project, not a Git checkout")
    old = load_archive(args.old, args.old_sha256, args.old_commit)
    new = load_archive(args.new, args.new_sha256, args.new_commit)
    changes = []
    affected_dirs = set()
    for key in sorted(old.keys() | new.keys()):
        current = read_existing(root, key)
        if current != old.get(key) and not (args.mode == "recover" and current == new.get(key)):
            raise ValueError(f"local change or path collision: {key}; stopped before writing")
        if current != new.get(key):
            changes.append(key)
        # A recovery can see the target bytes left by a run that failed during directory sync.
        if old.get(key) != new.get(key):
            affected_dirs.update(root / parent for parent in key.parents)
    print(f"Verified {len(old)} base and {len(new)} target entries, {len(changes)} changes.")
    if args.mode == "check":
        return
    for key in changes:
        p = root / key
        if key not in new:
            p.unlink()
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        mode = stat.S_IMODE(p.stat().st_mode) & 0o666 if p.exists() else 0o644
        with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as tmp:
            try:
                tmp.write(new[key])
                tmp.flush()
                os.fchmod(tmp.fileno(), mode)
                os.fsync(tmp.fileno())
                os.replace(tmp.name, p)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
    # Persist child entries before the parent entries that name newly created directories.
    for directory in sorted(affected_dirs, key=lambda path: len(path.parts), reverse=True):
        try:
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        except FileNotFoundError:
            # Recovery may target an absent file whose old directory was never created.
            continue
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    for key in old.keys() | new.keys():
        if read_existing(root, key) != new.get(key):
            raise ValueError(f"post-update verification failed: {key}")
    print(f"Verified installed source: {args.new_commit}")


if __name__ == "__main__":
    main()
