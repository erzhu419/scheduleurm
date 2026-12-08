"""Native file locks used by the scheduler's cooperating local processes."""

from __future__ import annotations

import os

if os.name != "nt":
    from fcntl import LOCK_EX, LOCK_NB, LOCK_SH, LOCK_UN, flock
else:
    import errno
    import msvcrt
    import time

    LOCK_SH = 1
    LOCK_EX = 2
    LOCK_NB = 4
    LOCK_UN = 8

    def flock(file, operation: int) -> None:
        """Lock byte zero; Windows serializes shared readers as well as writers."""
        fd = file if isinstance(file, int) else file.fileno()
        offset = os.lseek(fd, 0, os.SEEK_CUR)
        try:
            if operation & LOCK_UN:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                return
            while True:
                os.lseek(fd, 0, os.SEEK_SET)
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    return
                except OSError as exc:
                    if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                        raise
                    if operation & LOCK_NB:
                        raise BlockingIOError(exc.errno, exc.strerror) from exc
                    time.sleep(0.05)
        finally:
            os.lseek(fd, offset, os.SEEK_SET)
