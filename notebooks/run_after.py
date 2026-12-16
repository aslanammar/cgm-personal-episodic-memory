"""Chain jobs: wait until <log> contains <n> occurrences of <marker>, then run <cmd...> with stdout/err to <outlog>.
usage: py notebooks/run_after.py <log> <n> <marker> <outlog> <cmd> [args...]   (log '-' = no wait)"""
import sys, time, subprocess, os
log, n, marker, outlog, cmd = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5:]
while log != '-':
    try:
        if open(log, encoding='utf-8', errors='ignore').read().count(marker) >= n: break
    except FileNotFoundError:
        pass
    time.sleep(30)
time.sleep(10)
with open(outlog, 'w') as f:
    subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=os.environ.copy())
