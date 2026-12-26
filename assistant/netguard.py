"""Refuse every network connection that is not to the loopback address.

Installed at start-up by the backend, evaluation runs and training, so a library that tries to
phone home fails loudly instead of leaking. Downloads in setup run without it.
"""

import asyncio
import ipaddress
import socket
import sys
from collections.abc import Callable
from typing import Any

_installed = False
_refused = 0  # connections refused since the process started, shown on the Privacy page


class NetworkBlockedError(OSError):
    """Raised when code tries to reach a host that is not this machine."""


def is_loopback(host: object) -> bool:
    if not isinstance(host, str | bytes):
        return False
    name = host.decode() if isinstance(host, bytes) else host
    name = name.strip("[]").split("%", 1)[0]
    if name.lower() in {"localhost", "localhost.localdomain"}:
        return True
    try:
        address = ipaddress.ip_address(name)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped.is_loopback
    return address.is_loopback


def _refuse(message: str) -> NetworkBlockedError:
    global _refused
    _refused += 1
    return NetworkBlockedError(message)


def _check(address: object) -> None:
    if isinstance(address, tuple) and address and not is_loopback(address[0]):
        raise _refuse(f"PersonalGPT is offline: refused a connection to {address[0]!r}")


def install() -> None:
    """Patch socket entry points once per process. Safe to call more than once."""
    global _installed
    if _installed:
        return
    _installed = True

    original_getaddrinfo = socket.getaddrinfo
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_sendto = socket.socket.sendto

    def guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host is not None and not is_loopback(host):
            raise _refuse(f"PersonalGPT is offline: refused to resolve {host!r}")
        return original_getaddrinfo(host, *args, **kwargs)

    def guarded_connect(self: socket.socket, address: Any) -> None:
        _check(address)
        original_connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: Any) -> int:
        _check(address)
        return original_connect_ex(self, address)

    def guarded_sendto(self: socket.socket, data: Any, *args: Any) -> int:
        _check(args[-1])
        return original_sendto(self, data, *args)

    socket.getaddrinfo = guarded_getaddrinfo
    socket.socket.connect = guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = guarded_connect_ex  # type: ignore[method-assign]
    socket.socket.sendto = guarded_sendto  # type: ignore[method-assign]

    # asyncio's Windows proactor connects through ConnectEx, which skips socket.connect.
    if sys.platform == "win32":
        proactor = asyncio.windows_events.IocpProactor
        original_proactor_connect: Callable[..., Any] = proactor.connect

        def guarded_proactor_connect(self: Any, conn: socket.socket, address: Any) -> Any:
            _check(address)
            return original_proactor_connect(self, conn, address)

        proactor.connect = guarded_proactor_connect  # type: ignore[method-assign]


def installed() -> bool:
    return _installed


def refused() -> int:
    """How many connections and look-ups the guard refused in this process, and in the file reader's
    processes it started, which report theirs with each file (round 7, row 7.9)."""
    return _refused


def add_refused(count: int) -> None:
    """Count refusals another process of the app reported: the file reader, which has its own guard."""
    global _refused
    _refused += max(0, count)
