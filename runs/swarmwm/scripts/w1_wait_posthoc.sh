#!/bin/bash
# wait for both post-hoc logs to finish (done or error)
W=/home/uservutl/work/swarmwm/w1
sleep 30
until [ $(grep -lE "^done|Traceback" $W/posthoc_p1.log $W/posthoc_p2.log 2>/dev/null | wc -l) -eq 2 ]; do sleep 20; done
grep -hE "AMOTA|BOOT|Trace|Error|done" $W/posthoc_p1.log $W/posthoc_p2.log
