"""Atomic file writes shared by the file tools and the session log."""

import os
import tempfile


def write_atomic(path: str, content: str, private: bool = False) -> None:
    """Write a file atomically: a temp file is written first, then renamed.

    An interrupted write can therefore never leave a half-written file
    behind. The temp file is created with mode ``0600`` (``os.mkstemp``),
    so it cannot be observed half-written by another user; with
    ``private`` the final file also gets restrictive permissions after
    the rename (sensitive content such as the session log).

    When the target file already exists, its permission bits are kept:
    an edited executable shell script stays executable.
    """
    directory = os.path.dirname(os.path.abspath(path)) or "."
    mode: int | None = None
    try:
        mode = os.stat(path).st_mode & 0o7777
    except OSError:
        pass
    fd, tmp_path = tempfile.mkstemp(dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        os.unlink(tmp_path)
        raise
    if private:
        os.chmod(tmp_path, 0o600)
    elif mode is not None:
        os.chmod(tmp_path, mode)
    os.replace(tmp_path, path)
