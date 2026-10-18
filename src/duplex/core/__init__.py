"""Duplex core contracts: value types, protocols, clock, cancellation, events, config.

Everything in ``duplex.core`` is frozen at the end of the foundation wave. Later
changes go through an orchestrator-approved ``contract:`` PR. Import from the
submodules directly (``from duplex.core.types import AudioFrame``); this package
does not re-export to keep import graphs explicit and cycle-free.
"""
