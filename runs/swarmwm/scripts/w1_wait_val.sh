#!/bin/bash
# wait until all three val logs are finished (done or error)
W=/home/uservutl/work/swarmwm/w1
until [ $(grep -lE "^done|Traceback" $W/val_p1_s0.log $W/val_p2_s0.log $W/val_p3_s0.log 2>/dev/null | wc -l) -eq 3 ]; do sleep 20; done
grep -hE "VAL|BOOT|Trace|Error|ms/frame" $W/val_p*_s0.log
