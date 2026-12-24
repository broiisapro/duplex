#!/bin/sh
# Bring the Duplex infrastructure (LiveKit + Jaeger) up or down for the port
# base in DUPLEX_PORT_BASE. Used by the Makefile:
#
#   make infra-up    start it, wait for both healthchecks (90 s)
#   make infra-down  remove its containers, networks and volumes
#
# With SIP_ADDRESS set to an address of this computer, `up` also starts the
# phone service on it (compose.sip.yml). `down` removes that too.
#
# On success `up` prints exactly:  infra: livekit healthy, jaeger healthy
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
compose_file="$script_dir/compose.yml"
phone_file="$script_dir/compose.sip.yml"

case "${1:-}" in
    up | down) action="$1" ;;
    *)
        echo "usage: infra/stack.sh up|down" >&2
        exit 2
        ;;
esac

# Resolve and export the ports and the compose project name for this base.
set -a
eval "$("$script_dir/ports.sh")"
set +a

if [ "$action" = "down" ]; then
    docker compose -f "$compose_file" down --volumes --remove-orphans
    echo "infra: down ($COMPOSE_PROJECT_NAME)"
    exit 0
fi

# `up --wait` waits for the healthchecks; compose output goes to stderr so
# stdout carries exactly the success line below.
set -- -f "$compose_file"
if [ -n "${SIP_ADDRESS:-}" ]; then
    set -- "$@" -f "$phone_file"
fi
if docker compose "$@" up -d --wait --wait-timeout 90 1>&2; then
    echo "infra: livekit healthy, jaeger healthy"
    exit 0
fi

echo "infra: stack did not become healthy within 90s ($COMPOSE_PROJECT_NAME)" >&2
docker compose "$@" logs --no-color 1>&2 || true
exit 1
