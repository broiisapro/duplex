"""Contract suites: the frozen protocol semantics, asserted for every engine.

Each ``test_*_contract.py`` module has the same two parts:

1. ``IMPLEMENTATIONS`` -- one entry per implementation. An entry is a small
   frozen dataclass with a ``name``, a ``make`` factory (plus optional pytest
   marks on the factory parameter) and, when the implementation is a fake or a
   scripted double, an ``expects`` mapping with its exact expected values.
2. Invariant tests -- assertions that follow only from the protocol docstring
   in :mod:`duplex.core.protocols`. They run for every entry, never type-check
   the object under test, and read scripted values from ``case.expects`` (or
   skip the expectation-specific assertion when the entry has no such row).

Appending an engine is one ``IMPLEMENTATIONS`` entry plus, for a fake, one
``expects`` row. No invariant test changes. Real engines that need Apple
Silicon carry ``pytest.mark.mlx`` on their factory parameter, so the GPU-lock
plugin still serialises them and the default CI job deselects them.

Worked example: adding a second VAD engine.

.. code-block:: python

    @dataclass(frozen=True)
    class VADCase:
        name: str
        make: Callable[[], VADEngine]
        expects: Mapping[str, Any] = field(default_factory=dict)

    IMPLEMENTATIONS = [
        VADCase("my-vad", MyVAD, {"start_ns": 60_000_000, "end_ns": 80_000_000}),
        # ...existing entries...
    ]

The invariant tests then run against ``my-vad`` automatically. If it needs a
real model, mark the entry:

    VADCase("my-vad", pytest.param(MyVAD, marks=pytest.mark.mlx), {...})

Rules:

* per-implementation values (exact frame counts, scripted transcripts, play
  times) live in ``expects`` or in a direct unit test of the fake at the bottom
  of the module -- never as an ``isinstance(..., Fake*)`` branch inside an
  invariant test;
* an invariant test may skip an assertion only through an explicit key in
  ``expects`` (for example ``"exact_partial_text": False``), so the reason is
  visible in the table next to the implementation;
* the transport suite is the one module with a richer per-engine driver (an
  implementation supplies the observation hooks its protocol exposes); see
  ``test_transport_contract.py`` for the shape a new transport must provide.
"""
