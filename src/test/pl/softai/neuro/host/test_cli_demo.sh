#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../../../../.." && pwd)"
CLI="${ROOT}/build/neuro_cli"
if [[ ! -x "${CLI}" ]]; then
  CLI="${ROOT}/neuro_cli"
fi
if [[ ! -x "${CLI}" ]]; then
  echo "neuro_cli not found (expected build/neuro_cli)" >&2
  exit 1
fi

out="$("${CLI}" demo)"
echo "${out}"

echo "${out}" | grep -q 'AND(1,1) -> 1'
echo "${out}" | grep -q 'demo PASSED'
echo "OK   cli demo"
