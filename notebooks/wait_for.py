"""Wait (max <sec> s) until <log> contains <n> occurrences of <marker>; then print matching progress lines.
usage: py notebooks/wait_for.py <log> <n> <marker> [sec=580] [grep=ep|BEST]"""
import sys, time, re
log, n, marker = sys.argv[1], int(sys.argv[2]), sys.argv[3]
sec = float(sys.argv[4]) if len(sys.argv) > 4 else 580; pat = sys.argv[5] if len(sys.argv) > 5 else r'"ep"|BEST|Error|Traceback'
t0 = time.time(); txt = ''
while time.time() - t0 < sec:
    try: txt = open(log, encoding='utf-8', errors='ignore').read()
    except FileNotFoundError: txt = ''
    if txt.count(marker) >= n: break
    time.sleep(15)
lines = [l[:170] for l in txt.splitlines() if re.search(pat, l)]
print('\n'.join(lines[-8:]))
print('FOUND' if txt.count(marker) >= n else 'TIMEOUT', round(time.time() - t0))
