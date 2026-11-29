"""Owned short physical preflight, separate from published 0.9.15 driving tests.

No detector, weights, weather evaluation or driving-success scoring.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import socket
import subprocess
import time


def wait_for_rpc(carla_api, server, timeout, on_retry):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError('Owned server exited during startup')
        # A client constructed before the listener is ready can keep timing out
        # even when a newly constructed client already connects successfully.
        client = carla_api.Client('127.0.0.1', 2000)
        client.set_timeout(min(2, max(.01, deadline - time.monotonic())))
        try:
            client.get_world()
            return client
        except RuntimeError as exc:
            on_retry(str(exc))
            time.sleep(min(1, max(0, deadline - time.monotonic())))
    raise RuntimeError('Owned server startup timed out')


def main():
    import carla
    from preflight_town03_routes import routes, validate
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--server-exe', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--historical', type=Path, default=Path(__file__).parents[1]/'results/repair/town03_route_preflight.json')
    p.add_argument('--max-candidates', type=int, default=4)
    p.add_argument('--startup-timeout', type=float, default=90)
    p.add_argument('--render-mode', choices=('offscreen', 'windowed'), default='offscreen',
                   help='Windowed is a renderer startup fallback; the owned window stays hidden.')
    p.add_argument('--quality', choices=('Low', 'Epic'), default='Low')
    p.add_argument('--families', nargs='+',
                   choices=('pedestrian', 'stationary_vehicle', 'lead_brake', 'cut_in', 'vehicle_crossing'),
                   default=['pedestrian', 'stationary_vehicle', 'lead_brake', 'cut_in', 'vehicle_crossing'])
    p.add_argument('--graphics-api', choices=('default', 'dx11', 'dx12'), default='default')
    p.add_argument('--startup-profile', choices=('detailed', 'minimal'), default='detailed',
                   help='Minimal omits the extra Unreal console/unattended logging flags.')
    a = p.parse_args()
    if a.max_candidates < 1 or not math.isfinite(a.startup_timeout) or a.startup_timeout <= 0:
        p.error('max-candidates and startup-timeout must be positive')
    if not a.server_exe.is_file():
        p.error('server-exe must name an existing executable')
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1', 2000)) == 0:
            raise RuntimeError('Existing RPC service; refusing to change another CARLA world')
    a.output.mkdir(parents=True, exist_ok=False)
    record = {'purpose': 'physical_preflight_only', 'version_family': '0.9.16',
              'map': 'Town03', 'tested': [], 'status': 'starting', 'render_mode': a.render_mode,
              'quality': a.quality, 'startup_profile': a.startup_profile, 'graphics_api': a.graphics_api,
              'requested_families': list(dict.fromkeys(a.families)),
              'preflight_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'independence': 'NOT established. Road and spawn filters require view/region audit against all historical data.',
              'limits': 'No detector/controller, new driving success, fault injection or localization score.'}
    def save():
        (a.output/'preflight.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    save()
    (a.output/'preflight_snapshot.py').write_bytes(Path(__file__).read_bytes())
    helper = Path(__file__).with_name('preflight_town03_routes.py')
    (a.output/'route_validator_snapshot.py').write_bytes(helper.read_bytes())
    record['route_validator_sha256'] = hashlib.sha256(helper.read_bytes()).hexdigest()
    history = json.loads(a.historical.read_text(encoding='utf-8'))
    blocked = [history[k] for k in ('confirmation_route', 'diagnosis_route')]
    info = subprocess.STARTUPINFO()
    info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    info.wShowWindow = 0
    log = (a.output/'server.log').open('w', encoding='utf-8')
    render_args = ['-RenderOffScreen'] if a.render_mode == 'offscreen' else ['-windowed', '-ResX=800', '-ResY=600']
    server_args = [*render_args, '-nosound', '-quality-level=' + a.quality, '-carla-rpc-port=2000']
    if a.graphics_api != 'default':
        server_args.append('-' + a.graphics_api)
    if a.startup_profile == 'detailed':
        server_args += ['-unattended', '-stdout', '-FullStdOutLogOutput', '-log']
    record['server_executable'] = a.server_exe.name
    record['server_arguments'] = server_args
    started = time.monotonic()
    server = subprocess.Popen([str(a.server_exe.resolve()), *server_args],
                              cwd=str(a.server_exe.parent.resolve()), startupinfo=info, stdout=log, stderr=subprocess.STDOUT)
    record['owned_server_pid'] = server.pid
    save()
    try:
        def retry(error):
            record['last_rpc_error'] = error
            record['startup_elapsed_s'] = time.monotonic() - started
            save()
        client = wait_for_rpc(carla, server, a.startup_timeout, retry)
        client.set_timeout(5)
        record.update(client_version=client.get_client_version(), server_version=client.get_server_version())
        record['rpc_ready_elapsed_s'] = time.monotonic() - started
        record['status'] = 'rpc_ready'
        save()
        if record['client_version'] != record['server_version'] or not record['server_version'].startswith('0.9.16'):
            raise RuntimeError('Version mismatch; no preflight attempted')
        print('Client/server', record['server_version'], flush=True)
        client.set_timeout(100)
        record['status'] = 'loading_map'
        save()
        world = client.get_world()
        record['initial_map'] = world.get_map().name
        save()
        if record['initial_map'].rsplit('/', 1)[-1] != 'Town03':
            world = client.load_world('Town03')
        record['actual_map'] = world.get_map().name
        if record['actual_map'].rsplit('/', 1)[-1] != 'Town03':
            raise RuntimeError('Unexpected map; no physical checks attempted')
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = .05
        settings.no_rendering_mode = True
        world.apply_settings(settings)
        record['first_tick_frame'] = world.tick()
        for offset, (index, spawn, waypoint) in enumerate(routes(world.get_map())):
            xy = [spawn.location.x, spawn.location.y]
            if any(waypoint.road_id == old['road_id'] or math.dist(xy, old['xy']) < 50 for old in blocked):
                continue
            item = {'route_offset': offset, 'spawn_index': index, 'road_id': waypoint.road_id,
                    'lane_id': waypoint.lane_id, 'xy': xy,
                    'spawn_z_m': spawn.location.z, 'spawn_yaw_deg': spawn.rotation.yaw}
            route_points = [waypoint]
            for _ in range(35):
                choices = route_points[-1].next(2.)
                if len(choices) != 1:
                    raise RuntimeError('Candidate route changed during geometry export')
                route_points.append(choices[0])
            item['route'] = [dict(x=point.transform.location.x, y=point.transform.location.y,
                                  z=point.transform.location.z, yaw=point.transform.rotation.yaw)
                             for point in route_points]
            record['status'] = 'checking'
            save()
            item['checks'] = validate(world, spawn, waypoint, families=record['requested_families'])
            item['all_requested_physical_checks_pass'] = (
                set(item['checks']) == set(record['requested_families']) and all(v['ok'] for v in item['checks'].values()))
            item['all_five_physical_checks_pass'] = len(item['checks']) == 5 and all(v['ok'] for v in item['checks'].values())
            record['tested'].append(item)
            print('Candidate', offset, 'road', waypoint.road_id, item['all_requested_physical_checks_pass'], flush=True)
            save()
            if len(record['tested']) >= a.max_candidates:
                break
        record['status'] = 'physical_checks_completed'
    except Exception as exc:
        record['status'] = 'error'
        record['error'] = str(exc)
        raise
    finally:
        # Kill only the tree started above, never any pre-existing server.
        cleanup = subprocess.run(['taskkill', '/PID', str(server.pid), '/T', '/F'], capture_output=True, text=True)
        record['owned_cleanup_returncode'] = cleanup.returncode
        server.wait(timeout=30)
        record['server_returncode'] = server.returncode
        record['total_elapsed_s'] = time.monotonic() - started
        log.close()
        save()


if __name__ == '__main__':
    main()
