#!/bin/bash
# usage: run_one.sh ARM GENERATIONS SEED [SNAPSHOTS]
V=/tmp/claude-0/s/053510900313/scratchpad/audit/core_verify
cd /home/user/learning-to-learn || exit 1
out="$V/evolve_$1_g$2_s$3.out"
PYTHONDONTWRITEBYTECODE=1 /home/user/.venvs/ltl/bin/python "$V/v_evolve.py" "$1" "$2" "$3" $4 > "$out" 2>&1
echo "exit $?" >> "$out"
