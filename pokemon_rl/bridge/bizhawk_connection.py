from __future__ import annotations

import socket
import time


class BizHawkConnection:
    def __init__(self, host: str, port: int, timeout: float) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self.sock: socket.socket | None = None

    def connect(self) -> bool:
        for attempt in range(1, 11):
            try:
                self.close()
                self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.sock.settimeout(self.timeout)
                self.sock.connect((self.host, self.port))
                ready = self._receive()
                if ready != "READY":
                    raise RuntimeError(f"Unexpected handshake from BizHawk bridge: {ready!r}")
                return True
            except (ConnectionRefusedError, socket.timeout) as exc:
                print(
                    f"BizHawk connection attempt {attempt}/10 failed: {exc}. "
                    "Retrying in 1 second..."
                )
                time.sleep(1)
            except OSError as exc:
                print(
                    f"BizHawk connection attempt {attempt}/10 failed with socket error: {exc}. "
                    "Retrying in 1 second..."
                )
                time.sleep(1)

        print(
            f"Failed to connect to BizHawk bridge at {self.host}:{self.port} "
            "after 10 attempts."
        )
        return False

    def send_action(self, action: int) -> str:
        if self.sock is None:
            raise RuntimeError("BizHawk socket is not connected.")
        self.sock.sendall(f"{int(action)}\n".encode("utf-8"))
        return self._receive()

    def reset(self) -> str:
        if self.sock is None:
            raise RuntimeError("BizHawk socket is not connected.")
        self.sock.sendall(b"RESET\n")
        return self._receive()

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None

    def _receive(self) -> str:
        if self.sock is None:
            raise RuntimeError("BizHawk socket is not connected.")

        chunks: list[str] = []
        while True:
            data = self.sock.recv(4096)
            if not data:
                raise ConnectionError("BizHawk bridge closed the connection.")

            decoded = data.decode("utf-8")
            newline_index = decoded.find("\n")
            if newline_index != -1:
                chunks.append(decoded[:newline_index])
                return "".join(chunks).strip()

            # TCP is a byte stream, so multiple recv() calls may be needed before
            # a single newline-terminated state message is complete.
            chunks.append(decoded)
