# Bundled trace sessions

The static trace explorer (`pnpm build:pages`, output in `web/dist-pages/`)
ships one JSON per recorded session, plus an `index.json` session list.

The build always bundles every `fixtures/traces/*.json` file (the sample
sessions used by the tests). Real recorded sessions — `duplex serve` writes
`runs/<session_id>/trace.v1.json` — are dropped in **this directory** at ship
time; the build copies the whole directory next to the explorer page. Nothing
is fetched from a backend at runtime.
