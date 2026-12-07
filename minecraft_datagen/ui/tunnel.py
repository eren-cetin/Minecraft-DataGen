"""Print a browsable URL, and the SSH tunnel needed to reach it.

Split out of the app modules so a server can log this without importing the rollout stack
-- which drags in torch, minerl and a Minecraft launch just to print a line.

Stdlib only.
"""

import getpass
import logging
import socket

log = logging.getLogger(__name__)

_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def log_access(host: str, port: int, title: str = "Minecraft DataGen UI") -> None:
    """Log where to point a browser, with the tunnel command when one is needed.

    Args:
        host: The interface the server bound to.
        port: The port it bound to.
        title: Name of the app, since more than one server logs this.
    """
    fqdn = socket.getfqdn()
    user = getpass.getuser()
    # 0.0.0.0 is not a browsable address; show something that resolves.
    shown = fqdn if host == "0.0.0.0" else host
    log.info("%s -> http://%s:%d", title, shown, port)

    if fqdn in _LOOPBACK or fqdn.startswith("127."):
        return  # already local; no tunnel to describe

    if host in _LOOPBACK:
        log.info("  from your machine:  ssh -N -L %d:127.0.0.1:%d %s@%s", port, port, user, fqdn)
        log.info("  behind a login node, add:  -J %s@<login-host>", user)
    else:
        log.info("  from your machine:  ssh -N -L %d:%s:%d %s@<login-host>", port, fqdn, port, user)

    log.info("  then browse to:  http://127.0.0.1:%d", port)
