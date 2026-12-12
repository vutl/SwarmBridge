#!/bin/bash
cd /mnt/c/Users/USER/Documents/SwarmBridge/swarmbridge/experiments/swarmwm/w0
/home/uservutl/envs/semcom-a/bin/python -m pytest -q -p no:cacheprovider test_planning2.py test_planning.py 2>&1 | grep -E "assert|Error|passed|failed|mode" | head -20
