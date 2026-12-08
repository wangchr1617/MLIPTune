"""Hold an exclusive interprocess lock for the lifetime of a context."""
from contextlib import contextmanager
import errno
import os
import time


@contextmanager
def file_lock(path):
    """Serialize writers on a stable lock file shared by every process."""
    with path.open("a+b") as handle:
        if os.name == "posix":
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
        elif os.name == "nt":
            import msvcrt

            # Windows can lock a byte region beyond EOF. Keep the lock file empty.
            handle.seek(0)
            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    time.sleep(0.05)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            raise RuntimeError(f"Workflow locking is unavailable on platform {os.name!r}")
