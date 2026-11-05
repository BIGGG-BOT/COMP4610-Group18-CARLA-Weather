"""Resumable frozen-protocol CARLA dispatcher. Never stops an unowned server.

A case is complete when the simulator trial is valid, including negative driving
outcomes. Runtime failures are retained and retried separately (maximum three).
Diagnosis gets only the run path; injection answers remain in the scoring design.
"""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--design', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--server-exe', type=Path, default=Path('D:/CARLA_0.9.15/WindowsNoEditor/CarlaUE4.exe'))
    p.add_argument('--chunk-size', type=int, default=10)
    a = p.parse_args()
    design = json.loads(a.design.read_text(encoding='utf-8'))
    cases = design['cases']
    assert len({c['id'] for c in cases}) == len(cases)
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=True)
    fingerprint = {'design': digest(a.design), 'sources': {n: digest(ROOT / n) for n in
        ['run_repair_batch_v5.py', 'run_predictive_scenarios.py', 'predictive_control.py', 'control_modules.py', 'diagnose_repaired_v4.py',
         'collect_weather_training.py', 'verify_visible_misses.py', 'weather_suite_scenarios.json']},
        'weights': {str(Path(c['weights']).resolve()): digest(c['weights']) for c in cases}, 'runner_script':'run_predictive_scenarios.py'}
    frozen = a.output / 'protocol.json'
    if frozen.exists():
        assert json.loads(frozen.read_text()) == fingerprint, 'Protocol or checkpoint changed; use a NEW output directory'
    else:
        save(frozen, fingerprint)
        save(a.output / 'design.json', design)
        for n in fingerprint['sources']:
            (a.output / ('frozen_' + n)).write_bytes((ROOT / n).read_bytes())
    history_path = a.output / 'attempts.json'
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    results_path = a.output / 'results.json'
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    done = {r['case_id'] for r in results if r['status'] != 'error'}
    if len(done) == len(cases):
        print('Already complete', flush=True)
        return 0
    # Training and simulator must not compete for this laptop GPU.
    record = json.loads(Path(design['training_record']).read_text())
    assert record['status'] == 'complete', 'Finish existing training/evaluation first'
    with socket.socket() as sock:
        assert sock.connect_ex(('127.0.0.1', 2000)) != 0, 'RPC 2000 occupied; will not kill existing server'
    import carla
    server = None
    served = 0
    try:
        for case in cases:
            cid = case['id']
            if cid in done:
                continue
            while cid not in done:
                attempts = sum(h['case_id'] == cid for h in history)
                if attempts >= 3:
                    raise RuntimeError('Three attempts failed for ' + cid + '; inspect retained logs')
                if server is None:
                    info = subprocess.STARTUPINFO()
                    info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                    info.wShowWindow = 0
                    log = (a.output / f'server_{len(history):03d}.log').open('a')
                    server = subprocess.Popen([str(a.server_exe), '-quality-level=Epic', '-RenderOffScreen', '-nosound'],
                        cwd=a.server_exe.parent, startupinfo=info, stdout=log, stderr=subprocess.STDOUT)
                    save(a.output / 'owned_server.json', {'pid': server.pid, 'started_unix': time.time()})
                    print('Owned CARLA PID', server.pid, flush=True)
                    ready = False
                    for _ in range(100):
                        if server.poll() is not None:
                            break
                        try:
                            client = carla.Client('127.0.0.1', 2000)
                            client.set_timeout(2)
                            client.get_world()
                            ready = True
                            break
                        except RuntimeError:
                            time.sleep(1)
                    if not ready:
                        raise RuntimeError('Owned server did not become ready')
                    served = 0
                parent = a.output / cid
                parent.mkdir(exist_ok=True)
                before = set(parent.glob('*/summary.json'))
                cmd = [sys.executable, str(ROOT / 'run_predictive_scenarios.py'), '--output-root', str(parent)]
                for name in ['weights', 'scenario', 'weather', 'speed', 'controller', 'map', 'route-offset',
                             'seed', 'scenario-id', 'fault', 'fault-start', 'fault-duration', 'timeout']:
                    if name in case:
                        cmd += ['--' + name, str(case[name])]
                if case.get('oracle'):
                    cmd.append('--oracle')
                started = time.time()
                with (parent / f'attempt_{attempts + 1}.log').open('w', encoding='utf-8') as trial_log:
                    try:
                        proc = subprocess.run(cmd, stdout=trial_log, stderr=subprocess.STDOUT, timeout=360)
                        paths = set(parent.glob('*/summary.json')) - before
                        assert len(paths) == 1, 'Missing or ambiguous summary'
                        run = next(iter(paths)).parent
                        summary = json.loads((run / 'summary.json').read_text())
                        assert proc.returncode == 0 and summary['status'] != 'error', summary.get('error')
                        subprocess.run([sys.executable, str(ROOT / 'diagnose_repaired_v4.py'), '--run', str(run)],
                            stdout=trial_log, stderr=subprocess.STDOUT, check=True, timeout=30)
                        diagnosis = json.loads((run / 'diagnosis_v4.json').read_text())
                        row = {'case_id': cid, 'status': summary['status'], 'task_success': summary['task_success'],
                            'collision': bool(summary['collision_events']), 'route_completed': summary['success_reached_goal_without_collision'],
                            'suspected_modules': diagnosis['suspected_modules'], 'run_directory': str(run),
                            'wall_s': time.time() - started, 'case': case}
                        done.add(cid)
                    except Exception as error:
                        row = {'case_id': cid, 'status': 'error', 'error': repr(error), 'case': case,
                               'wall_s': time.time() - started, 'run_directory': str(parent)}
                history.append(row)
                results = [r for r in results if r['case_id'] != cid] + [row]
                save(history_path, history)
                save(results_path, results)
                print(f'{len(done)}/{len(cases)} {cid}: {row["status"]} ({row["wall_s"]:.1f}s)', flush=True)
                served += 1
                save(a.output / 'progress.json', {'valid': len(done), 'planned': len(cases), 'last': cid,
                    'last_status': row['status'], 'complete': len(done) == len(cases)})
                if served >= a.chunk_size or row['status'] == 'error':
                    subprocess.run(['taskkill', '/PID', str(server.pid), '/T', '/F'],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    server.wait(timeout=30)
                    log.close()
                    server = None
                    time.sleep(3)
    finally:
        if server is not None:
            subprocess.run(['taskkill', '/PID', str(server.pid), '/T', '/F'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            server.wait(timeout=30)
            log.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
