#!/bin/sh
# Run a suite's calls from a container with a bad network, once per profile.
# Started by `make eval-netem`; infra/netem/README.md says what is measured.
#
# Reads (from the environment):
#   SUITE  a suite from evals/suites whose calls all have recorded speech:
#          smoke (the default) or ci
#   OUT    where the results go (default: evals/results/netem)
#
# LiveKit is started when it isn't running, and only then stopped at the end.
# The clinic and the agent server (fake engines) always belong to this run, so
# their ports must be free. Exits with 1 when any profile or any call failed,
# and with 2 when the run can't start.
set -eu

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH='' cd -- "$script_dir/../.." && pwd)
cd "$root"

uv="${UV:-uv}"
suite="${SUITE:-smoke}"
out="${OUT:-evals/results/netem}"
case "$out" in /*) ;; *) out="$root/$out" ;; esac

if [ ! -f "evals/suites/$suite.yaml" ]; then
  echo "eval-netem: there is no suite '$suite' in evals/suites" >&2
  exit 2
fi

set -a
eval "$(sh infra/ports.sh)"
set +a
if [ "$(uname -s)" = Darwin ]; then
  # Docker runs in a virtual machine here, which has a name for the Mac.
  relay_network=bridge
  host=host.docker.internal
else
  relay_network=host
  host=127.0.0.1
fi
git_sha=$(git rev-parse HEAD)
uid=$(id -u)
gid=$(id -g)
export NETEM_IMAGE="$COMPOSE_PROJECT_NAME-netem"
export NETEM_LIVEKIT_NETWORK="${COMPOSE_PROJECT_NAME}_default"
export NETEM_RELAY_NETWORK="$relay_network" NETEM_HOST="$host"
export NETEM_OUT="$out" NETEM_UID="$uid" NETEM_GID="$gid" NETEM_GIT_SHA="$git_sha"
# The day every suite is written for.
export CLINIC_TODAY=2026-11-02

for port in "$AGENT_PORT" "$CLINIC_PORT"; do
  if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$port/"; then
    echo "eval-netem: something already answers on port $port; stop it, or set DUPLEX_PORT_BASE" >&2
    exit 2
  fi
done

stack_started=""
clinic_pid=""
server_pid=""
netem() { docker compose -p "$COMPOSE_PROJECT_NAME-netem" -f infra/netem/compose.yml "$@"; }

teardown() {
  netem down --volumes >/dev/null 2>&1 || true
  for pid in $server_pid $clinic_pid; do
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
  if [ -n "$stack_started" ]; then sh infra/stack.sh down >/dev/null 2>&1 || true; fi
}
trap teardown EXIT
trap 'exit 130' INT TERM

wait_for() { # url, name, log
  i=0
  until curl -sf "$1" >/dev/null 2>&1; do
    i=$((i + 1))
    if [ "$i" -gt 90 ]; then
      echo "eval-netem: $2 did not become ready" >&2
      cat "$3" >&2
      exit 1
    fi
    sleep 1
  done
}

profiles=$("$uv" run python infra/netem/netem.py profiles)

# Results of an earlier run must never pass for this one's.
mkdir -p "$out"
for profile in $profiles; do rm -rf "${out:?}/$profile"; done
rm -f "$out/summary.json" "$out/networks.json" "$out/report.md"

netem build caller

if [ -z "$(docker compose -f infra/compose.yml ps --status running -q livekit)" ]; then
  stack_started=1
  sh infra/stack.sh up
fi

CLINIC_ADMIN=1 "$uv" run clinic serve --seed 1234 >"$out/clinic.log" 2>&1 &
clinic_pid=$!
wait_for "http://127.0.0.1:$CLINIC_PORT/health" "the clinic" "$out/clinic.log"
"$uv" run duplex serve --engines fake >"$out/agent.log" 2>&1 &
server_pid=$!
wait_for "http://127.0.0.1:$AGENT_PORT/api/health" "the agent" "$out/agent.log"

# A profile that fails doesn't stop the others. What went wrong is in its
# folder, and a profile that left nothing there counts as failed too.
for profile in $profiles; do
  code=0
  netem run --rm -T caller caller "$profile" "$suite" || code=$?
  echo "eval-netem: $profile ended with exit code $code"
done

"$uv" run python infra/netem/netem.py combine --suite "$suite" --out "$out" --git-sha "$git_sha"
