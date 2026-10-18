#!/bin/sh
# Print the DUPLEX_PORT_BASE for the current CI job.
#
# Self-hosted runners run one job at a time and are named duplex-mac-<N>
# (N = 1, 2, ...): the base is 20000 + N * 1000, so two runners can never
# share a base even when their jobs bind several derived ports (the offsets
# span 80..882, see infra/ports.sh).
#
# Any other runner name (a GitHub-hosted VM after ship) falls back to
# 30000 + (GITHUB_RUN_ID % 30) * 1000; GitHub-hosted runners are isolated
# VMs, so any base is safe.
#
# The highest derived port is base + 882 (LiveKit ICE/UDP), so no base may
# exceed 64653 (README/PRD port scheme; see MAX_PORT_BASE in
# src/duplex/config_ports.py).
set -eu

runner="${RUNNER_NAME:-}"
run_id="${GITHUB_RUN_ID:-0}"
max_base=64653

number=""
case "$runner" in
    duplex-mac-*)
        suffix="${runner#duplex-mac-}"
        case "$suffix" in
            '' | *[!0-9]*) number="" ;;
            *) number="$suffix" ;;
        esac
        ;;
esac

if [ -n "$number" ]; then
    base=$((20000 + number * 1000))
else
    base=$((30000 + (run_id % 30) * 1000))
fi

if [ "$base" -gt "$max_base" ]; then
    echo "ci-port-base.sh: base $base (RUNNER_NAME='$runner') exceeds $max_base" >&2
    exit 1
fi

echo "$base"
