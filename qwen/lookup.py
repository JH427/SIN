"""CPU prompt lookup. Build the two persistent helpers with scheduler/build.sh."""

from array import array
from pathlib import Path
from struct import pack, unpack
from subprocess import PIPE, Popen, TimeoutExpired
from threading import Lock

_BIN = Path(__file__).resolve().parents[1] / "build" / "scheduler"


class Lookup:
    """One synchronous Python -> Blood -> FTLC -> Python pipeline."""

    def __init__(self):
        self._lock = Lock()
        self._closed = False
        self._policy = Popen([_BIN / "policy"], stdin=PIPE, stdout=PIPE)
        try:
            self._worker = Popen(
                [_BIN / "lookup"], stdin=self._policy.stdout, stdout=PIPE
            )
        except BaseException:
            self._policy.stdin.close()
            self._policy.wait()
            raise
        finally:
            self._policy.stdout.close()

    def propose(self, history: list[int], limit: int) -> list[int]:
        """Copy following tokens from the longest earlier suffix match (latest on ties)."""
        with self._lock:
            if self._closed:
                raise RuntimeError("lookup closed")
            n = len(history)
            if n < 2 or limit <= 0:
                return []
            if n > 1 << 20:
                raise ValueError("lookup supports at most 1048576 tokens")
            # Native unsigned int is little-endian u32 on Horizon.
            tokens = array("I", history)
            request = self._policy.stdin
            reply = self._worker.stdout
            request.write(pack("<II", n, min(limit, n)))
            request.write(tokens)
            request.flush()
            header = reply.read(4)
            if len(header) != 4:
                raise RuntimeError("lookup pipeline exited")
            (count,) = unpack("<I", header)
            if count > limit or count >= n:
                raise RuntimeError("invalid lookup count")
            data = reply.read(count * 4)
            if len(data) != count * 4:
                raise RuntimeError("truncated lookup reply")
            return array("I", data).tolist()

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._worker.stdout.close()
            try:
                self._policy.stdin.close()
            except BrokenPipeError:
                pass
            for child in (self._policy, self._worker):
                try:
                    child.wait(timeout=1)
                except TimeoutExpired:
                    child.kill()
                    child.wait()
