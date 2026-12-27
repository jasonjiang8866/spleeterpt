"""Exchange one encrypted calibration bundle between sequential GPU workers."""

import hashlib
import os
import re
import stat
import time
from contextlib import contextmanager
from pathlib import Path

from precision_transfer import descriptor


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _check_plain(data):
    pin = descriptor()
    if len(data) != pin["bytes"] or _digest(data) != pin["sha256"]:
        raise ValueError("Unexpected calibration bundle")


@contextmanager
def _slot(root, experiment, commitment):
    if not re.fullmatch(r"[0-9]{1,20}-1", experiment) or not re.fullmatch(
        r"[0-9a-f]{64}", commitment
    ):
        raise ValueError("Invalid transfer identity")
    # The caller verifies the mount and its snapshot. Never create a directory
    # or traverse a path supplied by either worker inside that mount.
    if root.absolute() != root.resolve(strict=True):
        raise ValueError("Unexpected volume path")
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        yield directory, f"spt-precision-{experiment}-{commitment}.age"
    finally:
        os.close(directory)


def _read(directory, name, expected):
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Invalid transfer receipt")
    size = descriptor()["bytes"]
    # age v1 uses one 16-byte tag per 64 KiB chunk. Allow for the variable
    # single-recipient binary header and nonce, never an unbounded read.
    payload = size + 16 * ((size + 65535) // 65536)
    maximum = payload + 4096
    for pause in (0, 1, 2, 4, 8, 16):
        if pause:
            time.sleep(pause)
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        except FileNotFoundError:
            continue  # A newly closed object may not yet be visible.
        with os.fdopen(fd, "rb") as src:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or not payload < info.st_size <= maximum:
                raise ValueError("Unexpected volume object type or size")
            data = src.read(maximum + 1)
        if len(data) != info.st_size or _digest(data) != expected:
            raise ValueError("Encrypted calibration receipt mismatch")
        return data
    raise TimeoutError("Encrypted calibration object not visible")


def publish(root: Path, experiment: str, commitment: str, recipient: str, data: bytes) -> str:
    """Write ciphertext once, then read it back after close. Never overwrite or retry writes."""
    import pyrage

    _check_plain(data)
    with _slot(root, experiment, commitment) as (directory, name):
        sealed = pyrage.encrypt(data, [pyrage.x25519.Recipient.from_str(recipient.strip())])
        expected = _digest(sealed)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        fd = os.open(name, flags, 0o600, dir_fd=directory)
        with os.fdopen(fd, "wb") as dest:
            if dest.write(sealed) != len(sealed):
                raise OSError("Short encrypted calibration write")
        del sealed
        _read(directory, name, expected)
        return expected


def cleanup(root: Path, experiment: str, commitment: str, expected: str) -> None:
    """Verify the receipt, unlink once and confirm absence on this mount."""
    with _slot(root, experiment, commitment) as (directory, name):
        _read(directory, name, expected)
        os.unlink(name, dir_fd=directory)
        # A stale listing or a new object at the same name must never trigger a second unlink.
        for pause in (0, 1, 2, 4, 8, 16):
            if pause:
                time.sleep(pause)
            try:
                os.stat(name, dir_fd=directory, follow_symlinks=False)
            except FileNotFoundError:
                return
        raise TimeoutError("Encrypted calibration object still visible after deletion")


def consume(root: Path, experiment: str, commitment: str, identity: str, expected: str) -> bytes:
    """Authenticate and verify the bundle before removing this run's sealed object."""
    import pyrage

    with _slot(root, experiment, commitment) as (directory, name):
        sealed = _read(directory, name, expected)
    try:
        data = pyrage.decrypt(sealed, [pyrage.x25519.Identity.from_str(identity.strip())])
    except (pyrage.DecryptError, pyrage.IdentityError):
        raise ValueError("Cannot authenticate encrypted calibration") from None
    del sealed
    _check_plain(data)
    cleanup(root, experiment, commitment, expected)
    return data
