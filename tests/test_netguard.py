import socket
import subprocess
import sys
from pathlib import Path

import pytest

from assistant.netguard import is_loopback

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("host", ["127.0.0.1", "127.8.9.1", "::1", "localhost", "[::1]", "::ffff:127.0.0.1"])
def test_loopback_hosts_allowed(host: str) -> None:
    assert is_loopback(host)


@pytest.mark.parametrize("host", ["10.0.0.1", "8.8.8.8", "example.com", "0.0.0.0", "::", "192.168.1.5"])
def test_other_hosts_refused(host: str) -> None:
    assert not is_loopback(host)


def _run_guarded(body: str) -> subprocess.CompletedProcess[str]:
    """Run code in a fresh process so the patched socket module never leaks into other tests."""
    code = "from assistant import netguard; netguard.install()\n" + body
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=60)


def test_guard_blocks_outside_connections_and_dns() -> None:
    result = _run_guarded(
        "import socket\n"
        "from assistant.netguard import NetworkBlockedError\n"
        "for fn in (lambda: socket.create_connection(('93.184.216.34', 80), timeout=2),\n"
        "           lambda: socket.getaddrinfo('example.com', 443),\n"
        "           lambda: socket.socket().connect(('10.255.255.1', 80)),\n"
        "           lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
        "                   .sendto(b'x', ('8.8.8.8', 53))):\n"
        "    try:\n"
        "        fn(); print('LEAK')\n"
        "    except NetworkBlockedError:\n"
        "        print('blocked')\n"
    )
    assert result.stdout.split() == ["blocked"] * 4, result.stderr


def test_guard_blocks_asyncio_numeric_addresses() -> None:
    result = _run_guarded(
        "import asyncio\n"
        "from assistant.netguard import NetworkBlockedError\n"
        "async def main():\n"
        "    try:\n"
        "        await asyncio.wait_for(asyncio.open_connection('1.1.1.1', 80), 3)\n"
        "        print('LEAK')\n"
        "    except NetworkBlockedError:\n"
        "        print('blocked')\n"
        "asyncio.run(main())\n"
    )
    assert result.stdout.strip() == "blocked", result.stderr


def test_guard_allows_loopback() -> None:
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(8)
    port = server.getsockname()[1]
    try:
        result = _run_guarded(
            "import socket, asyncio\n"
            f"socket.create_connection(('127.0.0.1', {port}), timeout=2).close()\n"
            "async def main():\n"
            f"    r, w = await asyncio.open_connection('localhost', {port}); w.close()\n"
            "asyncio.run(main()); print('ok')\n"
        )
    finally:
        server.close()
    assert result.stdout.strip() == "ok", result.stderr


def test_install_is_idempotent() -> None:
    result = _run_guarded("netguard.install(); print(netguard.installed())")
    assert result.stdout.strip() == "True"


@pytest.mark.parametrize(
    "start",
    [
        "from assistant.files import worker; worker.main()",
        "from forge import train; train.train = lambda *a, **k: {}; "
        "train.run_config(type('Cfg', (), {'device': 'cpu'})())",
    ],
)
def test_the_file_reader_and_training_on_the_cpu_are_offline_too(start: str) -> None:
    """Only the app and GPU training installed the guard (round 3 review L5)."""
    code = f"{start}\nfrom assistant import netguard; print(netguard.installed())"
    done = subprocess.run(
        [sys.executable, "-c", code], input=b"", capture_output=True, timeout=120, check=True
    )
    assert done.stdout.decode().strip().splitlines()[-1] == "True"


def test_the_guard_counts_what_it_refused() -> None:
    """The Privacy page shows how many connections the guard refused since the app started (row 6.1).
    Loopback is allowed and not counted."""
    result = _run_guarded(
        "import socket\n"
        "for fn in (lambda: socket.getaddrinfo('example.com', 443),\n"
        "           lambda: socket.socket().connect(('10.255.255.1', 80))):\n"
        "    try:\n"
        "        fn()\n"
        "    except OSError:\n"
        "        pass\n"
        "socket.getaddrinfo('127.0.0.1', 80)\n"
        "print(netguard.refused())\n"
    )
    assert result.stdout.strip() == "2", result.stderr
