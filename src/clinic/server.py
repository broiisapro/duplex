"""The ``clinic serve`` implementation: uvicorn bound to the shared port scheme.

The clinic port comes from ``duplex.config_ports`` (PRD section 9): ``8100``
when ``DUPLEX_PORT_BASE`` is unset or empty, ``base + 100`` otherwise. The
startup line names the fictional clinic and the resolved URL.
"""

from __future__ import annotations

import logging

import uvicorn

from clinic.app import create_app
from clinic.models import CLINIC_NAME
from duplex.config_ports import port_base_from_env, resolve_ports

_LOGGER = logging.getLogger("clinic")


def resolve_port(port: int | None = None) -> int:
    """The port to serve on: an explicit override, else the port scheme's clinic port."""
    if port is not None:
        return port
    return resolve_ports(port_base_from_env()).clinic


def run(seed: int, host: str = "127.0.0.1", port: int | None = None) -> None:
    """Serve the mock clinic with uvicorn until interrupted."""
    resolved = resolve_port(port)
    app = create_app(seed=seed)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    _LOGGER.info("serving %s at http://%s:%d (seed=%d)", CLINIC_NAME, host, resolved, seed)
    # The access log would print the caller's question: GET /faq?q=my+name+is+...
    uvicorn.run(app, host=host, port=resolved, log_level="info", access_log=False)
