#!/bin/bash
V=/tmp/claude-0/s/053510900313/scratchpad/audit/tasks_verify
cd /home/user/learning-to-learn
export PYTHONPATH=/home/user/learning-to-learn:$V PYTHONDONTWRITEBYTECODE=1
for fam in mixture regression_stream teacher_student; do
  timeout 400 /home/user/.venvs/ltl/bin/python $V/v6_families.py --family $fam > $V/v6_$fam.out 2>&1
done
echo done_b
