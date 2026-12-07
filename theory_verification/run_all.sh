#!/usr/bin/env bash
# Re-run every verification script; fails on any error or nan in output.
set -euo pipefail
PY=${PY:-python3}
cd "$(dirname "$0")"
for t in t1 t2 t3 t4 t5 t6 t7 t8 t9 t10 t11 t12 t13 t14; do
  out=$("$PY" -W error "$t.py" 2>&1)
  if echo "$out" | grep -qi '\bnan\b\|Traceback'; then echo "== $t FAILED"; echo "$out"; exit 1; fi
  echo "== $t ok"; echo "$out" | sed 's/^/   /'
done
