"""Per-epoch process resident memory monitoring without an extra dependency."""
from pathlib import Path
from threading import Event, Thread
import os
import sys


def _rss_reader():
    if sys.platform.startswith("linux"):
        page_size = os.sysconf("SC_PAGE_SIZE")
        statm = Path("/proc/self/statm")
        if statm.is_file():
            return lambda: int(statm.read_bytes().split()[1]) * page_size

    if sys.platform == "darwin":
        import ctypes as c

        class BasicTaskInfo(c.Structure):
            _pack_ = 4
            _fields_ = [("virtual_size", c.c_uint64), ("resident_size", c.c_uint64),
                        ("peak_size", c.c_uint64), ("timing_and_policy", c.c_int32 * 6)]

        libc = c.CDLL(None)
        task = c.c_uint.in_dll(libc, "mach_task_self_").value
        task_info = libc.task_info
        task_info.argtypes = (c.c_uint, c.c_uint, c.POINTER(BasicTaskInfo), c.POINTER(c.c_uint))

        def rss():
            info = BasicTaskInfo()
            count = c.c_uint(c.sizeof(info) // c.sizeof(c.c_uint))
            # Mach's MACH_TASK_BASIC_INFO flavor returns byte counts.
            if task_info(task, 20, c.byref(info), c.byref(count)):
                raise OSError("Could not measure process RSS with task_info")
            return info.resident_size

        return rss

    if os.name == "nt":
        import ctypes as c
        from ctypes import wintypes as w

        class ProcessMemoryCounters(c.Structure):
            _fields_ = [("size", w.DWORD), ("page_faults", w.DWORD),
                        ("peak_rss", c.c_size_t), ("rss", c.c_size_t), ("other", c.c_size_t * 6)]

        current_process = c.WinDLL("kernel32").GetCurrentProcess
        current_process.restype = w.HANDLE
        process = current_process()
        memory = c.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        memory.argtypes = (w.HANDLE, c.POINTER(ProcessMemoryCounters), w.DWORD)
        memory.restype = w.BOOL

        def rss():
            info = ProcessMemoryCounters()
            size = c.sizeof(info)
            if not memory(process, c.byref(info), size):
                raise c.WinError(c.get_last_error())
            return info.rss

        return rss

    return None


class PeakRSS:
    """Take process RSS samples through an epoch, including both endpoints."""

    interval = 0.05

    def __init__(self, read):
        self._read = read
        self._stop = Event()
        self._thread = Thread(target=self._sample, name="mlip-tune-rss", daemon=True)
        self.peak = None

    @classmethod
    def create(cls):
        return cls(_rss_reader())

    def _observe(self):
        if self._read is not None:
            try:
                current = self._read()
            except (OSError, ValueError, IndexError):
                return
            self.peak = current if self.peak is None else max(self.peak, current)

    def _sample(self):
        while not self._stop.wait(self.interval):
            self._observe()

    def __enter__(self):
        self._observe()
        if self._read is not None:
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._read is not None:
            self._thread.join()
            self._observe()
