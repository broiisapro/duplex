"""Duplex core contracts: value types, protocols, clock, cancellation, events, config.

Everything in ``duplex.core`` is a shared contract: a change to it goes through a
``contract:`` pull request of its own. Import from the
submodules directly (``from duplex.core.types import AudioFrame``); this package
does not re-export to keep import graphs explicit and cycle-free.
"""
