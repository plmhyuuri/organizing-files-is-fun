"""Small, standard-library filesystem safety helpers.

The functions here deliberately do not know about classification or history
formats. They provide exclusive creation, safe locking, atomic replacement,
file identity snapshots and a verified cross-filesystem copy primitive.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import os
import secrets
import stat
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Callable

_IDENTITY_FIELDS = ("dev", "ino", "size", "mtime_ns")
_COPY_CHUNK = 1024 * 1024


def canonical_path(path: Path | str) -> Path:
    """Return an absolute path with symlinks in existing components resolved."""
    return Path(path).expanduser().resolve(strict=False)


def fsync_directory(directory: Path) -> None:
    """Best-effort directory fsync after a rename/unlink."""
    try:
        fd = os.open(str(directory), os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in {errno.EINVAL, errno.EBADF, errno.EROFS}:
            raise
    finally:
        os.close(fd)


def _fsync_file(fd: int) -> None:
    os.fsync(fd)


def atomic_write_bytes(path: Path, data: bytes, mode: int = 0o600) -> None:
    """Atomically replace ``path`` using an exclusive temporary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            _fsync_file(handle.fileno())
        os.replace(tmp_path, path)
        fsync_directory(path.parent)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def atomic_write_text(path: Path, text: str, mode: int = 0o600) -> None:
    atomic_write_bytes(path, text.encode("utf-8"), mode=mode)


def atomic_write_with(
    path: Path, writer: Callable[[BinaryIO], None], mode: int = 0o600
) -> None:
    """Atomically replace ``path``, letting ``writer`` write binary content."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as handle:
            writer(handle)
            handle.flush()
            _fsync_file(handle.fileno())
        os.replace(tmp_path, path)
        fsync_directory(path.parent)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def write_exclusive_bytes(path: Path, data: bytes, mode: int = 0o600) -> None:
    """Create a brand-new file and fail if the path already exists."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open(str(path), flags, mode)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            _fsync_file(handle.fileno())
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            path.unlink()
        except OSError:
            pass
        raise
    fsync_directory(path.parent)


def unique_backup_path(path: Path, tag: str) -> Path:
    """Return a unique sibling path, e.g. ``history.json.<stamp>-<token>.corrupt``."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return path.with_name(f"{path.name}.{stamp}-{secrets.token_hex(4)}.{tag}")


def acquire_lock(lock_path: Path) -> int:
    """Acquire an exclusive non-blocking flock without following symlinks."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW
    fd = os.open(str(lock_path), flags, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"Lock path is not a regular file: {lock_path}")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        os.close(fd)
        raise
    return fd


def release_lock(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        os.close(fd)
    except OSError:
        pass


def stat_identity(st: os.stat_result) -> dict[str, int]:
    return {
        "dev": int(st.st_dev),
        "ino": int(st.st_ino),
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
    }


def is_valid_identity(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    for field in _IDENTITY_FIELDS:
        item = value.get(field)
        if isinstance(item, bool) or not isinstance(item, int):
            return False
    return True


def lstat_identity(path: Path) -> dict[str, int]:
    """Return identity for a regular, non-symlink file."""
    st = os.lstat(path)
    if not stat.S_ISREG(st.st_mode):
        raise OSError(errno.EINVAL, f"Not a regular file: {path}")
    return stat_identity(st)


def identity_matches(
    path: Path, identity: object, *, include_ctime_ns: int | None = None
) -> bool:
    """True when ``path`` (without following symlinks) matches ``identity``."""
    if not is_valid_identity(identity):
        return False
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    assert isinstance(identity, dict)
    if any(int(st_identity) != identity[field] for field, st_identity in (
        ("dev", st.st_dev),
        ("ino", st.st_ino),
        ("size", st.st_size),
        ("mtime_ns", st.st_mtime_ns),
    )):
        return False
    if include_ctime_ns is not None and int(st.st_ctime_ns) != include_ctime_ns:
        return False
    return True


def same_filesystem(src: Path, dest_folder: Path) -> bool:
    try:
        return os.lstat(src).st_dev == os.stat(dest_folder).st_dev
    except OSError:
        return False


@dataclass(frozen=True)
class Reservation:
    path: Path
    dev: int
    ino: int
    fd: int | None = None


def reserve_destination(dest_folder: Path, filename: str, *, keep_fd: bool = False) -> Reservation:
    """Atomically claim a non-existing path with an exclusively created file."""
    dest_folder = Path(dest_folder)
    dest_folder.mkdir(parents=True, exist_ok=True)
    base = Path(filename)
    stem = base.stem
    suffix = base.suffix
    flags = (
        os.O_CREAT
        | os.O_EXCL
        | os.O_WRONLY
        | os.O_NOFOLLOW
        | os.O_CLOEXEC
    )
    counter = 0
    while True:
        name = filename if counter == 0 else f"{stem}_{counter}{suffix}"
        candidate = dest_folder / name
        try:
            fd = os.open(str(candidate), flags, 0o600)
        except FileExistsError:
            counter += 1
            continue
        st = os.fstat(fd)
        if keep_fd:
            return Reservation(candidate, int(st.st_dev), int(st.st_ino), fd)
        os.close(fd)
        return Reservation(candidate, int(st.st_dev), int(st.st_ino))


def release_reservation(reservation: Reservation, *, require_empty: bool = True) -> None:
    """Remove a reservation only if the path still refers to our placeholder."""
    try:
        st = os.lstat(reservation.path)
    except OSError:
        return
    if not stat.S_ISREG(st.st_mode):
        return
    if st.st_dev != reservation.dev or st.st_ino != reservation.ino:
        return
    if require_empty and st.st_size != 0:
        return
    try:
        os.unlink(reservation.path)
    except OSError:
        pass


def matches_reservation(path: Path, reservation: Reservation) -> bool:
    """True only while ``path`` is still our empty placeholder."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return (
        stat.S_ISREG(st.st_mode)
        and st.st_size == 0
        and st.st_dev == reservation.dev
        and st.st_ino == reservation.ino
    )


def owned_by_reservation(path: Path, reservation: Reservation) -> bool:
    """True when ``path`` is the regular file created for ``reservation``.

    Size is intentionally ignored: a partial or completed copy at the reserved
    temporary path still belongs to the reservation. Cleanup must verify this
    before deleting anything.
    """
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return (
        stat.S_ISREG(st.st_mode)
        and st.st_dev == reservation.dev
        and st.st_ino == reservation.ino
    )


def reservation_from_dict(path: Path, value: object) -> Reservation:
    if not isinstance(value, dict):
        raise ValueError("Invalid reservation identity")
    dev, ino = value.get("dev"), value.get("ino")
    if isinstance(dev, bool) or isinstance(ino, bool) or not isinstance(dev, int) or not isinstance(ino, int):
        raise ValueError("Invalid reservation identity")
    return Reservation(path, dev, ino)


def reservation_to_dict(reservation: Reservation) -> dict[str, int]:
    return {"dev": reservation.dev, "ino": reservation.ino}


def temp_name_for(move_id: str) -> str:
    return f".file_sorter-{move_id}.part"


def sha256_file(path: Path) -> str:
    """Hash a regular non-symlink file."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"Not a regular file: {path}")
        digest = hashlib.sha256()
        while True:
            chunk = os.read(fd, _COPY_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
        return digest.hexdigest()
    finally:
        os.close(fd)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError(errno.EIO, "Short write")
        view = view[written:]


def copy_file_verified(
    src: Path, temp: Reservation, source_identity: dict[str, int]
) -> str:
    """Copy ``src`` to the already-reserved temp path.

    Returns the SHA-256 digest. The copy is fsynced and read back before this
    function returns; the source inode and metadata must remain unchanged.
    """
    if not is_valid_identity(source_identity):
        raise OSError(errno.EINVAL, "Invalid source identity")
    src_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    src_fd = os.open(str(src), src_flags)
    temp_fd = None
    try:
        src_st_before = os.fstat(src_fd)
        if not stat.S_ISREG(src_st_before.st_mode):
            raise OSError(errno.EINVAL, f"Not a regular file: {src}")
        expected_source = stat_identity(src_st_before)
        if any(expected_source[key] != source_identity[key] for key in expected_source):
            raise OSError(errno.EIO, f"Source changed before copy: {src}")

        temp_flags = os.O_WRONLY | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC
        temp_fd = os.open(str(temp.path), temp_flags)
        temp_st = os.fstat(temp_fd)
        if (
            not stat.S_ISREG(temp_st.st_mode)
            or temp_st.st_dev != temp.dev
            or temp_st.st_ino != temp.ino
        ):
            raise OSError(errno.EIO, f"Temporary copy was replaced: {temp.path}")

        source_hash = hashlib.sha256()
        total = 0
        while True:
            chunk = os.read(src_fd, _COPY_CHUNK)
            if not chunk:
                break
            source_hash.update(chunk)
            _write_all(temp_fd, chunk)
            total += len(chunk)
        os.fsync(temp_fd)

        src_st_after = os.fstat(src_fd)
        if stat_identity(src_st_after) != stat_identity(src_st_before) or (
            src_st_after.st_ctime_ns != src_st_before.st_ctime_ns
        ):
            raise OSError(errno.EIO, f"Source changed during copy: {src}")
        if total != src_st_after.st_size:
            raise OSError(errno.EIO, f"Copied size does not match source: {src}")

        # Preserve the useful metadata a normal file move preserves. Ownership
        # and extended attributes are not changed.
        os.fchmod(temp_fd, stat.S_IMODE(src_st_after.st_mode))
        os.utime(
            temp_fd,
            ns=(src_st_after.st_atime_ns, src_st_after.st_mtime_ns),
        )
        os.fsync(temp_fd)
        os.close(temp_fd)
        temp_fd = None
        fsync_directory(temp.path.parent)
    finally:
        try:
            os.close(src_fd)
        except OSError:
            pass
        if temp_fd is not None:
            try:
                os.close(temp_fd)
            except OSError:
                pass

    try:
        temp_st_after = os.lstat(temp.path)
    except OSError as exc:
        raise OSError(errno.EIO, f"Temporary copy disappeared: {temp.path}") from exc
    if (
        not stat.S_ISREG(temp_st_after.st_mode)
        or int(temp_st_after.st_dev) != temp.dev
        or int(temp_st_after.st_ino) != temp.ino
        or int(temp_st_after.st_size) != total
    ):
        raise OSError(errno.EIO, f"Temporary copy changed during verification: {temp.path}")
    temp_hash = sha256_file(temp.path)
    if temp_hash != source_hash.hexdigest():
        raise OSError(errno.EIO, f"Verification failed for temporary copy: {temp.path}")
    return temp_hash
