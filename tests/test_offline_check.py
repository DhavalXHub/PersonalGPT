"""The offline check's watcher: which addresses count as leaving this computer."""

import socket
import subprocess
import sys

import pytest

from scripts.offline_check import Watcher, how_it_ended, offline, outside


@pytest.mark.parametrize(
    ("address", "leaves"),
    [
        ("127.0.0.1", False),
        ("127.8.9.10", False),
        ("::1", False),
        ("0.0.0.0", False),
        ("::ffff:127.0.0.1", False),
        ("192.168.1.20", True),  # the home router or another device is still another computer
        ("10.0.0.5", True),
        ("140.82.112.3", True),
        ("2606:4700::1111", True),
        ("fe80::1%12", True),
        ("not an address", True),
    ],
)
def test_outside(address: str, leaves: bool) -> None:
    assert outside(address) is leaves


def test_the_watcher_sees_a_child_process_connection_and_ignores_loopback() -> None:
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    port = server.getsockname()[1]
    code = f"import socket,time; s=socket.create_connection(('127.0.0.1',{port})); time.sleep(3)"
    parent = subprocess.Popen(
        [sys.executable, "-c", f"import subprocess,sys; subprocess.run([sys.executable,'-c',{code!r}])"]
    )
    try:
        conn, _ = server.accept()
        watcher = Watcher(parent.pid)
        watcher.look()
        assert watcher.looks == 1 and watcher.seen == []  # a loopback connection is not recorded
        assert any("python" in name.lower() for name in watcher.processes)
        conn.close()
    finally:
        parent.wait(10)
        server.close()


def test_a_failed_turn_reports_its_errors_finish_reason_and_token_count() -> None:
    events = [
        {"type": "start", "model": "m"},
        {"type": "error", "message": "The model stopped with an error."},
        {"type": "done", "meta": {"stats": {"finish": "error", "completion_tokens": 0}}},
    ]
    assert how_it_ended(events) == {
        "errors": ["The model stopped with an error."],
        "finish": "error",
        "completion_tokens": 0,
    }
    assert how_it_ended([]) == {"errors": [], "finish": None, "completion_tokens": None}


def test_wifi_off_is_judged_by_the_physical_adapters() -> None:
    """VirtualBox's host-only adapter and WSL's stay up with Wi-Fi off, so a check that counted every
    adapter could never record "Wi-Fi off" on this laptop."""
    virtual = ["Ethernet 2", "vEthernet (WSL (Hyper-V firewall))"]
    assert offline(virtual, [])
    assert not offline([*virtual, "Wi-Fi"], ["Wi-Fi"])
    assert not offline(virtual, None)  # Windows could not list them: every adapter counts
    assert offline([], None)
