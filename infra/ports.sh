#!/bin/sh
# Resolve the Duplex host ports from DUPLEX_PORT_BASE and print them as
# KEY=VALUE lines, ready to be evaluated:
#
#   eval "$(infra/ports.sh)"
#
# Unset or empty DUPLEX_PORT_BASE keeps the documented defaults; a base B
# derives every port from it so several worktrees, CI jobs and stacks can run
# side by side on one machine. The Python twin lives in
# src/duplex/config_ports.py and tests/test_ports.py keeps the two in sync.
set -eu

base="${DUPLEX_PORT_BASE:-}"

# The largest base for which the highest derived port (B+882, LiveKit UDP)
# stays below 65536: 64653 + 882 = 65535.
max_base=64653

if [ -z "$base" ]; then
    livekit_signal=7880
    livekit_tcp=7881
    livekit_udp=7882
    agent=8080
    clinic=8100
    web=5173
    otlp_grpc=4317
    jaeger_ui=16686
    project="duplex-default"
else
    case "$base" in
        *[!0-9]*)
            echo "ports.sh: DUPLEX_PORT_BASE must be a non-negative integer (got '$base')" >&2
            exit 2
            ;;
    esac
    if [ "$base" -gt "$max_base" ]; then
        echo "ports.sh: DUPLEX_PORT_BASE must be at most $max_base (got '$base')" >&2
        exit 2
    fi
    livekit_signal=$((base + 880))
    livekit_tcp=$((base + 881))
    livekit_udp=$((base + 882))
    agent=$((base + 80))
    clinic=$((base + 100))
    web=$((base + 173))
    otlp_grpc=$((base + 317))
    jaeger_ui=$((base + 686))
    project="duplex-$base"
fi

cat <<EOF
COMPOSE_PROJECT_NAME=$project
LIVEKIT_SIGNAL_PORT=$livekit_signal
LIVEKIT_TCP_PORT=$livekit_tcp
LIVEKIT_UDP_PORT=$livekit_udp
AGENT_PORT=$agent
CLINIC_PORT=$clinic
WEB_PORT=$web
OTLP_GRPC_PORT=$otlp_grpc
JAEGER_UI_PORT=$jaeger_ui
EOF
