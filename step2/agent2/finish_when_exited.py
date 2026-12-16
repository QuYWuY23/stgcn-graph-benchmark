"""Finish evidence after the already running baseline exits; no training restart."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'step2/agent2'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', default='baseline-seed2026')
    options = parser.parse_args()
    run = ROOT / 'step2/agent2' / options.run_name
    # Cross-tool process inspection is unavailable in the sandbox. Observe only
    # project artifacts; never open another sandbox process or restart training.
    def log_text(path):
        data = path.read_bytes()
        return data.decode('utf-16' if data.startswith(b'\xff\xfe') else 'utf-8-sig', errors='replace')

    print('Waiting for completed baseline artifacts: ' + options.run_name, flush=True)
    failed = False
    while True:
        stderr = log_text(OUT / (options.run_name + '.stderr.log'))
        if 'Traceback (most recent call last)' in stderr:
            failed = True
            break
        if (run / 'result.json').exists():
            manifest = json.loads((run / 'manifest.json').read_text(encoding='utf-8'))
            stdout = log_text(OUT / (options.run_name + '.log'))
            if manifest['status'] == 'completed' and 'BASELINE RESULT:' in stdout:
                try:
                    json.loads(stdout.split('BASELINE RESULT:', 1)[1])
                    break
                except ValueError:
                    pass  # The final JSON print has not finished yet.
        time.sleep(30)
    if failed:
        status = {'status': 'failed_before_result', 'run': options.run_name,
                  'reason': 'Baseline process exited without completed result.json; inspect training stderr.'}
    else:
        finished = subprocess.run([sys.executable, '-X', 'utf8', str(ROOT / 'step2/agent2/finalize_baseline.py'),
                                   '--run-name', options.run_name], cwd=str(ROOT),
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        status = {'status': 'verified_and_reported' if finished.returncode == 0 else 'finalization_failed',
                  'run': options.run_name, 'exit_code': finished.returncode,
                  'verification_output': finished.stdout.decode('utf-8', errors='replace')}
    (run / 'completion.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
    print(json.dumps(status, indent=2), flush=True)
    if status['status'] != 'verified_and_reported':
        sys.exit(1)


if __name__ == '__main__':
    main()
