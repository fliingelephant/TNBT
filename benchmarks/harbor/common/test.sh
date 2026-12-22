#!/bin/bash
set -eu
mkdir -p /logs/verifier
echo 0 > /logs/verifier/reward.txt
cp -R /logs/artifacts/submission/. /app/
chmod 700 /tests
python -I /opt/bench/bench score /app/solver.py --heldout /tests/heldout --report /logs/verifier/report.json
