#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../../../../.." && pwd)"
BIN="${ROOT}/build/neuro_cli"
OUT="${ROOT}/build/cli_xor.weights"
"$BIN" train-xor --epochs 3500 --out "$OUT"
Y00=$("$BIN" infer --weights "$OUT" --x 0 0)
Y11=$("$BIN" infer --weights "$OUT" --x 1 1)
Y01=$("$BIN" infer --weights "$OUT" --x 0 1)
awk -v a="$Y00" -v b="$Y11" -v c="$Y01" 'BEGIN {
  if (!(a < 0.5 && b < 0.5 && c > 0.5)) {
    print "FAIL cli xor thresholds", a, c, b > "/dev/stderr"
    exit 1
  }
  print "OK   cli xor thresholds", a, c, b
}'
