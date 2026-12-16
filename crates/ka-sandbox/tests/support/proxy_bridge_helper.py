#!/usr/bin/env python3
"""Test stand-in for ``ka ka-sandbox-proxy-bridge``.

ka-sandbox's bwrap backend runs the bridge as the sandbox init under a
domain-restricted policy (``<exe> <unix-sock> -- <argv...>``), and the
exe must be a program that speaks the bridge protocol. ka does; a test
harness binary does not — embedders point ``ka_sandbox::set_proxy_bridge_exe``
at this script instead (its shebang is rewritten to the host's python3,
because the sandbox clears PATH).

Mirrors ``trampoline.rs``: bind a namespace-local ``127.0.0.1:<port>``,
spawn argv with the proxy variables pointing at it, relay every
connection byte-for-byte to the host proxy's unix socket, exit with the
child's status.
"""
import os
import socket
import subprocess
import sys
import threading

sock_path = sys.argv[1]
argv = sys.argv[sys.argv.index("--") + 1 :]

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind(("127.0.0.1", 0))
server.listen(128)
url = "http://127.0.0.1:%d" % server.getsockname()[1]

env = dict(os.environ)
for name in (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "http_proxy",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
):
    env[name] = url
child = subprocess.Popen(argv, env=env)


def pump(source, sink):
    """One direction until EOF, then half-close the far side."""
    try:
        while True:
            data = source.recv(65536)
            if not data:
                break
            sink.sendall(data)
    except OSError:
        pass
    try:
        sink.shutdown(socket.SHUT_WR)
    except OSError:
        pass


def relay(client):
    try:
        host = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        host.connect(sock_path)
    except OSError:
        client.close()  # the host proxy is gone: fail closed
        return
    up = threading.Thread(target=pump, args=(client, host))
    up.start()
    pump(host, client)
    up.join()
    for sock in (client, host):
        try:
            sock.close()
        except OSError:
            pass


def accept():
    while True:
        client, _ = server.accept()
        threading.Thread(target=relay, args=(client,), daemon=True).start()


threading.Thread(target=accept, daemon=True).start()
status = child.wait()
sys.exit(status if status >= 0 else 128 - status)
