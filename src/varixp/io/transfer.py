"""Large downloads that survive a broken connection, and locks between processes."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from requests.exceptions import ChunkedEncodingError, ContentDecodingError
from tqdm.auto import tqdm
from urllib3.util.retry import Retry

from .schema import ArchiveError

BLOCK = 1 << 20  # bytes
BROKEN = (requests.ConnectionError, requests.Timeout, ChunkedEncodingError, ContentDecodingError)
TRIES = 4  # without any progress
WAIT = 2.0  # s, before the second try

_local = threading.local()


def http() -> requests.Session:
    """One session per thread, retrying brief server failures."""
    if not hasattr(_local, "session"):
        busy = [429, 500, 502, 503, 504]
        retry = Retry(total=4, backoff_factor=1, status_forcelist=busy, raise_on_status=False)
        _local.session = requests.Session()
        _local.session.mount("https://", HTTPAdapter(max_retries=retry))
    return _local.session


def download(url: str, path: Path, what: str) -> None:
    """Download to ``path`` with a progress bar, going on from what the file already holds.

    After a broken connection it continues where it stopped. If it gives up, the part stays in
    ``path``, so that the same call can finish it later.
    """
    failed = restarts = 0
    with path.open("ab") as file, tqdm(desc=what, unit="B", unit_scale=True, mininterval=1) as bar:
        while True:
            start = file.tell()
            try:
                headers = {"Range": f"bytes={start}-"} if start else {}
                with http().get(url, headers=headers, stream=True, timeout=(15, 60)) as reply:
                    if start and reply.status_code == 416:  # nothing is missing
                        return
                    if not reply.ok:
                        raise ArchiveError(f"{url} answered with HTTP {reply.status_code}.")
                    if start and reply.status_code != 206:  # this server cannot continue
                        start, restarts = 0, restarts + 1
                        file.truncate(0)
                    bar.total = start + int(reply.headers.get("Content-Length", 0)) or None
                    bar.n = start
                    for block in reply.iter_content(BLOCK):
                        file.write(block)
                        bar.update(len(block))
                if not bar.total or file.tell() >= bar.total:
                    return
                problem = "the connection was closed"
            except BROKEN as error:
                problem = type(error).__name__
            failed = failed + 1 if file.tell() == start else 0
            if max(failed, restarts) >= TRIES:
                raise ArchiveError(
                    f"The download of {url} broke off ({problem}). Check the connection and try "
                    "again."
                )
            time.sleep(WAIT * (failed + 1))


@contextmanager
def one_at_a_time(path: Path) -> Iterator[bool]:
    """Make other processes wait. The system frees the lock if this process dies.

    Gives False on network drives that have no locks. A thread can take the same lock twice.
    """
    held = _local.__dict__.setdefault("locks", {})
    if path in held:
        yield held[path]
        return
    with path.open("ab") as file:
        held[path] = _lock(file)
        try:
            yield held[path]
        finally:
            del held[path]


def _lock(file) -> bool:
    if sys.platform == "win32":
        import msvcrt

        while True:
            try:
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                return True
            except PermissionError:  # another process has it
                time.sleep(0.5)
    import fcntl

    try:
        fcntl.flock(file, fcntl.LOCK_EX)
    except OSError:
        return False
    return True
