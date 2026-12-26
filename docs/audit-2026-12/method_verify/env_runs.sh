#!/bin/bash
# Same short command under three SIMD code paths of the same torch build.
S=/tmp/claude-0/s/053510900313/scratchpad/audit/method_verify
P=/home/user/.venvs/ltl/bin/python
cd /home/user/learning-to-learn
for cap in avx512 avx2 default; do
  ATEN_CPU_CAPABILITY=$cap nice -n 5 $P evolve_update_rules.py --config-file $S/neat-config-pop12 --generations 8 --meta-train-tasks 3 --held-out-tasks 6 --long-horizon-steps 60 --random-seed 0 --output-dir $S/env_$cap > $S/env_$cap.stdout 2> $S/env_$cap.stderr
done
echo done > $S/env_runs.done
