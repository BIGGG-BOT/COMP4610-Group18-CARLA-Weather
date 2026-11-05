"""YOLO driving replay with EVALUATION-ONLY mask camera and raw training-candidate capture.

Extended prototype runner: five interaction families, selectable detectors and fault injection.

Exit 0 means a valid trial, NOT success; inspect summary.status.
Reference controller retains the previous policy. Repaired policies require evaluation.

RGB/YOLO longitudinal control with map-assisted steering.

Pedestrian ground truth is used ONLY by scenario generation and evaluation.
The safety controller receives detector boxes, never pedestrian actor positions.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import time
from datetime import datetime

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.ultralytics'))
import carla
from control_modules import estimate, hazards as select_hazards, sweep_overlap
from predictive_control import PedestrianMotion
from collect_weather_training import labels_from_mask, read_frame
import cv2
import numpy as np
from ultralytics import YOLO

DT = 0.05
WIDTH, HEIGHT, FOV = 800, 450, 90
FOCAL = WIDTH / (2 * math.tan(math.radians(FOV / 2)))


def safety_decision(detections, stop_distance=20.0, corridor_half_width=1.9):
    """Single-frame baseline. Geometry is approximate monocular box geometry."""
    hazards = []
    for det in detections:
        name = det['class_name']
        if name not in ('pedestrian', 'vehicle'):
            continue
        x1, y1, x2, y2 = det['box']
        physical_height = 1.7 if name == 'pedestrian' else 1.5
        distance = physical_height * FOCAL / max(y2 - y1, 1)
        lateral = ((x1 + x2) / 2 - WIDTH / 2) * distance / FOCAL
        det['estimated_distance_m'] = distance
        det['estimated_lateral_m'] = lateral
        if y2 > HEIGHT / 2 and distance < stop_distance and abs(lateral) < corridor_half_width:
            hazards.append(det)
    return bool(hazards), hazards


def choose_route(road_map, requested_length=70.0, route_offset=0):
    """Deterministically select an intersection-free straight stretch."""
    matched_routes=0
    for index, spawn in enumerate(road_map.get_spawn_points()):
        first = road_map.get_waypoint(spawn.location)
        if first.is_junction:
            continue
        points = [first]
        for _ in range(int(requested_length / 2)):
            choices = points[-1].next(2.0)
            if len(choices) != 1:
                break
            nxt = choices[0]
            yaw_error = (nxt.transform.rotation.yaw - first.transform.rotation.yaw + 180) % 360 - 180
            if nxt.is_junction or abs(yaw_error) > 3 or nxt.lane_id != first.lane_id:
                break
            points.append(nxt)
        if len(points) == int(requested_length / 2) + 1:
            if matched_routes < route_offset:
                matched_routes+=1
                continue
            return index, spawn, points
    raise RuntimeError('No suitable straight route found in requested map/offset.')


def transform_dict(transform):
    return {'x': transform.location.x, 'y': transform.location.y, 'z': transform.location.z,
            'yaw': transform.rotation.yaw}


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', choices=['empty', 'pedestrian', 'stationary_vehicle', 'lead_brake', 'cut_in', 'vehicle_crossing'], default='pedestrian')
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--map',default='Town01')
    parser.add_argument('--route-offset',type=int,default=0)
    parser.add_argument('--oracle',action='store_true',help='Diagnostic controls only; never ordinary model evaluation')
    parser.add_argument('--controller', choices=['reference', 'hold', 'footprint', 'predictive'], default='reference')
    parser.add_argument('--fault', choices=['none','detection_drop','geometry_bias','hazard_clear','brake_delay'], default='none')
    parser.add_argument('--fault-start', type=float, default=6.0)
    parser.add_argument('--fault-duration', type=float, default=1.0)
    parser.add_argument('--timeout', type=float, default=60.0, help='Simulation seconds')
    parser.add_argument('--speed', type=float, default=15.0, help='Target km/h')
    parser.add_argument('--seed', type=int, default=18)
    parser.add_argument('--weather', choices=['ClearNoon', 'HardRainNoon'], default='ClearNoon')
    parser.add_argument('--scenario-id', default='S01')
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    scenario_file = ROOT / 'weather_suite_scenarios.json'
    suite_design = json.loads(scenario_file.read_text(encoding='utf-8'))
    scenario_spec = next(s for s in suite_design['scenarios'] if s['id'] == args.scenario_id)
    direction = scenario_spec['direction']
    np.random.seed(args.seed)
    run_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + args.scenario + '_' + args.weather + '_' + args.controller + ('_ORACLE' if args.oracle else '_MODEL')
    out = args.output_root / run_id
    out.mkdir(parents=True)
    (out / 'runner_snapshot.py').write_bytes(Path(__file__).read_bytes())
    (out / 'control_modules_snapshot.py').write_bytes((ROOT / 'control_modules.py').read_bytes())
    (out / 'predictive_control_snapshot.py').write_bytes((ROOT / 'predictive_control.py').read_bytes())
    (out / 'keyframes').mkdir()
    capture_records=[]
    truth_rows=[]
    for kind in ['images','labels','masks']:(out/'ground_truth_samples'/kind).mkdir(parents=True)
    model_path = args.weights.resolve()
    model = YOLO(str(model_path))
    model.predict(np.zeros((HEIGHT, WIDTH, 3), np.uint8), device=0, imgsz=640, verbose=False)
    client = carla.Client('127.0.0.1', 2000)
    client.set_timeout(120)
    world = client.get_world()
    original_settings = world.get_settings()
    actors, rows, box_rows, collisions, events = [], [], [], [], []
    writer = None
    status, error = 'incomplete', None
    reached = stopped = resumed = crossing_started = crossing_finished = False
    first_frame = 0
    wall_start = None
    try:
        if world.get_map().name.rsplit('/', 1)[-1] != args.map:
            world = client.load_world(args.map)
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = DT
        settings.no_rendering_mode = False
        settings.substepping = True
        settings.max_substep_delta_time = 0.01
        settings.max_substeps = 10
        world.apply_settings(settings)
        world = client.reload_world(False)
        world.set_weather(getattr(carla.WeatherParameters, args.weather))
        applied_weather = world.get_weather()
        weather_parameters = {name: getattr(applied_weather, name) for name in dir(applied_weather)
                              if not name.startswith('_') and isinstance(getattr(applied_weather, name), (float, int))}
        road_map = world.get_map()
        route_index, spawn, waypoints = choose_route(road_map, route_offset=args.route_offset)
        origin = waypoints[0].transform.location
        forward = waypoints[0].transform.get_forward_vector()
        right = waypoints[0].transform.get_right_vector()
        route_length = 70.0
        crossing_distance = 34.0
        crossing_center = origin + forward * crossing_distance
        library = world.get_blueprint_library()
        bp = library.find('vehicle.tesla.model3')
        bp.set_attribute('role_name', 'group18_visual_baseline')
        if bp.has_attribute('color'):
            bp.set_attribute('color', '30,80,180')
        vehicle = world.spawn_actor(bp, spawn)
        actors.append(vehicle)
        vehicle.set_autopilot(False)
        vehicle.apply_control(carla.VehicleControl(brake=1.0))
        pedestrian = None
        if args.scenario == 'pedestrian':
            walker_bp = library.find('walker.pedestrian.0001')
            if walker_bp.has_attribute('is_invincible'):
                walker_bp.set_attribute('is_invincible', 'false')
            walker_location = crossing_center - right * (3.2 * direction)
            # Walker transform is at its feet, unlike the vehicle spawn offset.
            walker_location.z = origin.z + 0.1
            pedestrian = world.spawn_actor(walker_bp, carla.Transform(walker_location))
            actors.append(pedestrian)
            pedestrian.apply_control(carla.WalkerControl(speed=0.0))
        other_vehicle = None
        if args.scenario in ('stationary_vehicle', 'lead_brake', 'cut_in', 'vehicle_crossing'):
            offset = {'stationary_vehicle': 0., 'lead_brake': 0., 'cut_in': 3.5, 'vehicle_crossing': -8.}[args.scenario]
            longitudinal = 24. if args.scenario in ('lead_brake','cut_in') else crossing_distance
            loc = origin + forward * longitudinal + right * offset
            loc.z = spawn.location.z + 0.1
            yaw = spawn.rotation.yaw + (90 if args.scenario == 'vehicle_crossing' else 0)
            other_vehicle = world.spawn_actor(library.find('vehicle.audi.a2'), carla.Transform(loc, carla.Rotation(yaw=yaw)))
            actors.append(other_vehicle)
            other_vehicle.set_autopilot(False)
            other_vehicle.apply_control(carla.VehicleControl(brake=1.0))
        collision_sensor = world.spawn_actor(library.find('sensor.other.collision'),
                                            carla.Transform(), attach_to=vehicle)
        actors.append(collision_sensor)
        def on_collision(event):
            if first_frame and event.frame >= first_frame:
                impulse = event.normal_impulse
                collisions.append({'frame': event.frame, 'other': event.other_actor.type_id,
                                   'impulse': math.sqrt(impulse.x**2 + impulse.y**2 + impulse.z**2)})
        collision_sensor.listen(on_collision)
        camera_bp = library.find('sensor.camera.rgb')
        for key, value in [('image_size_x', str(WIDTH)), ('image_size_y', str(HEIGHT)),
                           ('fov', str(FOV)), ('sensor_tick', '0.0')]:
            camera_bp.set_attribute(key, value)
        camera = world.spawn_actor(camera_bp, carla.Transform(carla.Location(x=1.5, z=2.4)),
                                   attach_to=vehicle)
        actors.append(camera)
        frames = queue.Queue()
        camera.listen(frames.put)
        mask_bp = library.find('sensor.camera.instance_segmentation')
        for key,value in [('image_size_x',str(WIDTH)),('image_size_y',str(HEIGHT)),('fov',str(FOV)),('sensor_tick','0.0')]: mask_bp.set_attribute(key,value)
        mask_camera = world.spawn_actor(mask_bp,carla.Transform(carla.Location(x=1.5,z=2.4)),attach_to=vehicle)
        actors.append(mask_camera)
        masks = queue.Queue(); mask_camera.listen(masks.put)
        config = {'run_id': run_id, 'scenario': args.scenario, 'weather': args.weather, 'weather_parameters': weather_parameters,
                  'seed': args.seed, 'map': road_map.name, 'spawn_index': route_index,
                  'scenario_id': args.scenario_id, 'scenario_spec': scenario_spec,
                  'scenario_design_sha256': hashlib.sha256(scenario_file.read_bytes()).hexdigest(),
                  'start': transform_dict(spawn), 'route_length_m': route_length,
                  'route': [transform_dict(w.transform) for w in waypoints],
                  'crossing_at_m': crossing_distance, 'crossing_start_lateral_m': -3.2 * direction,
                  'crossing_end_lateral_m': 3.2 * direction, 'walker_spawn_z_m': origin.z + 0.1, 'walker_speed_m_s': scenario_spec['walker_speed_m_s'],
                  'crossing_trigger_remaining_m': scenario_spec['trigger_remaining_m'], 'target_speed_kmh': args.speed,
                  'timeout_sim_s': args.timeout, 'fixed_delta_seconds': DT,
                  'camera': {'width': WIDTH, 'height': HEIGHT, 'fov': FOV, 'mount_x': 1.5, 'mount_z': 2.4},
                  'detector': {'weights': model_path.name, 'sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
                               'confidence': 0.35, 'imgsz': 640, 'device': 'cuda:0'},
                  'controller': {'stop_distance_estimate_m': 20, 'corridor_half_width_estimate_m': 1.9,
                                 'vehicle_footprint_corridor_half_width_m': 1.15 if args.controller in ('footprint','predictive') else None,
                                 'safety_input': 'VISIBLE MASK BOXES: DIAGNOSTIC ORACLE ONLY' if args.oracle else 'YOLO detections only; mask labels are never used for hazard decisions',
                                 'navigation_input': 'map waypoints and ego pose; not purely visual driving',
                                 'temporal_detection_hold': args.controller in ('hold','footprint','predictive'), 'hold_seconds': .75 if args.controller in ('hold','footprint','predictive') else 0, 'variant': args.controller,
                                 'pedestrian_motion': 'Detector-only robust 0.8s visual lateral track, 2s anticipation, >=0.35m/s inward motion' if args.controller=='predictive' else None},
                  'fault_injection': {'type': args.fault, 'start_s': args.fault_start, 'duration_s': args.fault_duration},
                  'other_vehicle_motion': 'scripted target velocity with CARLA physics; prototype interactions, not naturalistic traffic',
                  'perception_source': 'ORACLE_DIAGNOSTIC_ONLY' if args.oracle else 'YOLO_MODEL', 'route_offset':args.route_offset,
                  'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  'control_modules_sha256': hashlib.sha256((ROOT / 'control_modules.py').read_bytes()).hexdigest(),
                  'predictive_control_sha256':hashlib.sha256((ROOT/'predictive_control.py').read_bytes()).hexdigest(),
                  'completion_policy': {'route_completed_at_m':68.0,'route_length_m':70.0,
                    'stationary_safe_stop':'20 consecutive WAIT samples (<0.2 m/s), obstacle longitudinal distance >3 m',
                    'proposal_98_percent':'Not claimed; retained historical 68/70 m threshold for comparability'},
                  'carla_version': client.get_server_version()}
        writer = cv2.VideoWriter(str(out / 'drive.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                 1 / DT, (WIDTH, HEIGHT + 96))
        if not writer.isOpened():
            raise RuntimeError('Could not create the video file.')
        # Settle actors and camera auto exposure with the ego brake held.
        for _ in range(30):
            frame_id = world.tick()
            while frames.get(timeout=30).frame != frame_id:
                pass
        # Read back only after synchronous settling: immediate set/get can record
        # the map's previous weather before the requested change becomes active.
        requested_weather = getattr(carla.WeatherParameters, args.weather)
        applied_weather = world.get_weather()
        weather_parameters = {name: getattr(applied_weather, name) for name in dir(applied_weather)
                              if not name.startswith('_') and isinstance(getattr(applied_weather, name), (float, int))}
        expected_weather = {name: getattr(requested_weather, name) for name in weather_parameters}
        if not all(math.isclose(value, expected_weather[name], abs_tol=1e-4, rel_tol=1e-5)
                   for name, value in weather_parameters.items()):
            raise RuntimeError('Active weather does not match requested preset after settling.')
        config['weather_parameters'] = weather_parameters
        config['weather_verified_after_settling'] = True
        save_json(out / 'config.json', config)
        wall_start = time.perf_counter()
        last_state = None
        hold_until = -1.0
        motion_tracker=PedestrianMotion()
        saved_keys = set()
        min_center_distance = float('inf')
        max_cross_track = 0.0
        for step in range(int(args.timeout / DT)):
            frame_id = world.tick()
            if not first_frame:
                first_frame = frame_id
            while True:
                frame = frames.get(timeout=30)
                if frame.frame == frame_id:
                    break
            sim_t = step * DT
            bgr = np.frombuffer(frame.raw_data, dtype=np.uint8).reshape(HEIGHT, WIDTH, 4)[:, :, :3].copy()
            if step in (0, 80, 100, 120, 160, 200):
                cv2.imwrite(str(out / 'keyframes' / f'sim_{sim_t:05.2f}_raw.png'), bgr)
            pose = vehicle.get_transform()
            displacement = pose.location - origin
            progress = displacement.x * forward.x + displacement.y * forward.y
            cross_track = displacement.x * right.x + displacement.y * right.y
            max_cross_track = max(max_cross_track, abs(cross_track))
            velocity = vehicle.get_velocity()
            speed = math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
            # These actor coordinates belong to the scenario/evaluation, never safety_decision.
            gt_distance, gt_lateral = None, None
            if pedestrian is not None:
                ped_location = pedestrian.get_location()
                delta = ped_location - crossing_center
                gt_lateral = delta.x * right.x + delta.y * right.y
                gt_distance = pose.location.distance(ped_location)
                min_center_distance = min(min_center_distance, gt_distance)
                if not crossing_started and progress >= crossing_distance - scenario_spec['trigger_remaining_m']:
                    crossing_started = True
                    events.append({'event': 'crossing_started', 'sim_s': sim_t, 'frame': frame_id})
                if crossing_started and not crossing_finished:
                    if gt_lateral * direction >= 3.2:
                        crossing_finished = True
                        pedestrian.apply_control(carla.WalkerControl(speed=0.0))
                        events.append({'event': 'crossing_finished', 'sim_s': sim_t, 'frame': frame_id})
                    else:
                        pedestrian.apply_control(carla.WalkerControl(direction=right * direction, speed=scenario_spec['walker_speed_m_s']))
            other_longitudinal = other_lateral = None
            if other_vehicle is not None:
                other_pose = other_vehicle.get_location()
                delta_other = other_pose - pose.location
                other_longitudinal = delta_other.x * forward.x + delta_other.y * forward.y
                other_lateral = delta_other.x * right.x + delta_other.y * right.y
                motion = carla.Vector3D()
                remaining = crossing_distance - progress
                if args.scenario == 'lead_brake':
                    if not crossing_started and progress >= 10.0:
                        crossing_started = True
                        events.append({'event':'lead_brake_started', 'sim_s':sim_t, 'frame':frame_id})
                    braking_event = next((e for e in events if e['event'] == 'lead_brake_started'), None)
                    motion = forward * (0. if braking_event and sim_t - braking_event['sim_s'] < 3.0 else 2.0)
                elif args.scenario == 'cut_in':
                    target_lat = (other_pose-origin).x*right.x + (other_pose-origin).y*right.y
                    motion = forward * 2.0 + right * (-1.0 if progress >= 5.0 and target_lat > 0.1 else 0.)
                elif args.scenario == 'vehicle_crossing':
                    if remaining <= 20.: crossing_started = True
                    motion = right * (2.0 if crossing_started else 0.)
                other_vehicle.apply_control(carla.VehicleControl(brake=1.0 if motion.length() < 0.01 else 0.0))
                other_vehicle.set_target_velocity(motion)
            inference_start = time.perf_counter()
            result = model.predict(bgr, device=0, imgsz=640, conf=0.35, verbose=False)[0]
            inference_ms = (time.perf_counter() - inference_start) * 1000
            detections = []
            for xyxy, confidence, cls in zip(result.boxes.xyxy.cpu().tolist(),
                                               result.boxes.conf.cpu().tolist(), result.boxes.cls.cpu().tolist()):
                detections.append({'class_name': result.names[int(cls)], 'confidence': confidence, 'box': xyxy})
            mask_frame = read_frame(masks,frame_id)
            mask = np.frombuffer(mask_frame.raw_data,dtype=np.uint8).reshape(HEIGHT,WIDTH,4)
            visible_truth = labels_from_mask(mask)
            if step % 10 == 0:
                stem = f'frame_{frame_id:08d}'
                folder = out/'ground_truth_samples'
                cv2.imwrite(str(folder/'images'/f'{stem}.jpg'),bgr)
                cv2.imwrite(str(folder/'masks'/f'{stem}.png'),mask)
                label_lines=[]
                for obj in visible_truth:
                    x1,y1,x2,y2=obj['box']
                    label_lines.append(f"{obj['class_id']} {(x1+x2)/2/WIDTH:.8f} {(y1+y2)/2/HEIGHT:.8f} {(x2-x1)/WIDTH:.8f} {(y2-y1)/HEIGHT:.8f}")
                (folder/'labels'/f'{stem}.txt').write_text('\n'.join(label_lines),encoding='utf-8')
                capture_records.append({'stem':stem,'frame':frame_id,'mask_frame':mask_frame.frame,'sim_s':sim_t,
                    'weather':args.weather,'ego_actor_id':vehicle.id,'target_actor_id':other_vehicle.id if other_vehicle is not None else None,
                    'target_longitudinal_m_eval_only':other_longitudinal,'target_lateral_m_eval_only':other_lateral,'labels':visible_truth,
                    'image_sha256':hashlib.sha256((folder/'images'/f'{stem}.jpg').read_bytes()).hexdigest(),
                    'label_sha256':hashlib.sha256((folder/'labels'/f'{stem}.txt').read_bytes()).hexdigest()})
            if args.oracle:
                detections=[{'class_name':'vehicle' if obj['class_id']==0 else 'pedestrian','confidence':1.,'box':obj['box']} for obj in visible_truth]
            # Oracle is explicitly flagged; ordinary control never consumes visible_truth.
            target_actor=other_vehicle if other_vehicle is not None else pedestrian
            target_depth=target_lateral_camera=None
            predicted_overlap=False
            if target_actor is not None:
                cam=camera.get_transform();inv=np.array(cam.get_inverse_matrix())
                loc=target_actor.get_transform().location
                local=inv @ np.array([loc.x,loc.y,loc.z,1.])
                target_depth=float(local[0]);target_lateral_camera=float(local[1])
                def footprint(actor):
                    vv=actor.bounding_box.get_world_vertices(actor.get_transform())
                    xx=[v.x*forward.x+v.y*forward.y for v in vv]
                    yy=[v.x*right.x+v.y*right.y for v in vv]
                    return (min(xx)+max(xx))/2,(min(yy)+max(yy))/2,(max(xx)-min(xx))/2,(max(yy)-min(yy))/2
                ax,ay,ahx,ahy=footprint(vehicle);bx,by,bhx,bhy=footprint(target_actor)
                rel=target_actor.get_velocity()-vehicle.get_velocity()
                predicted_overlap=sweep_overlap(ax,ay,bx,by,rel.x*forward.x+rel.y*forward.y,
                    rel.x*right.x+rel.y*right.y,ahx+bhx,ahy+bhy)
            truth_rows.append({'frame':frame_id,'sim_s':sim_t,'mask_frame':mask_frame.frame,
                'visible_boxes':visible_truth,'target_depth_m':target_depth,'target_lateral_m':target_lateral_camera,
                'predicted_overlap_2s_eval_only':predicted_overlap})

            fault_active = args.fault_start <= sim_t < args.fault_start + args.fault_duration
            if fault_active and args.fault == 'detection_drop': detections = []
            estimate(detections)
            if fault_active and args.fault == 'geometry_bias':
                for det in detections:
                    if 'estimated_lateral_m' in det: det['estimated_lateral_m'] += 6.0
            raw_hazard, hazard_boxes=select_hazards(detections,'footprint' if args.controller in ('footprint','predictive') else 'reference')
            motion_hazard=False
            if args.controller=='predictive':
                motion_hazard,motion_boxes=motion_tracker.update(detections,sim_t,speed)
                for d in motion_boxes:
                    if d not in hazard_boxes:hazard_boxes.append(d)
                raw_hazard=raw_hazard or motion_hazard
            hazard=raw_hazard
            if args.controller in ('hold','footprint','predictive'):
                if raw_hazard:hold_until=sim_t+0.75
                hazard=raw_hazard or sim_t<hold_until
            if fault_active and args.fault == 'hazard_clear': hazard = False
            for det in detections:
                box_rows.append({'frame': frame_id, 'sim_s': sim_t, 'class_name': det['class_name'],
                                 'confidence': det['confidence'], 'x1': det['box'][0], 'y1': det['box'][1],
                                 'x2': det['box'][2], 'y2': det['box'][3],
                                 'estimated_distance_m': det.get('estimated_distance_m'),
                                 'estimated_lateral_m': det.get('estimated_lateral_m'), 'estimated_half_width_m':det.get('estimated_half_width_m'),
                                 'hazard': det in hazard_boxes,
                                 'estimated_lateral_velocity_m_s':det.get('estimated_lateral_velocity_m_s'),
                                 'visual_track_id':det.get('visual_track_id'),'motion_hazard':det.get('motion_hazard',False)})
            # Map-assisted look-ahead steering; autopilot is explicitly disabled.
            lookahead = min(route_length, max(0, progress) + 6.0)
            target = origin + forward * lookahead
            desired_yaw = math.atan2(target.y - pose.location.y, target.x - pose.location.x)
            error_yaw = (desired_yaw - math.radians(pose.rotation.yaw) + math.pi) % (2 * math.pi) - math.pi
            steer = float(np.clip(1.4 * error_yaw, -0.6, 0.6))
            throttle, brake = 0.0, 0.0
            if progress >= route_length - 2.0:
                reached = True
                state, brake = 'GOAL', 1.0
            elif hazard:
                state, brake = ('WAIT' if speed < 0.2 else 'BRAKE'), 1.0
            else:
                state = 'CRUISE'
                speed_error = args.speed / 3.6 - speed
                throttle = float(np.clip(0.15 + 0.35 * speed_error, 0.0, 0.6))
                if speed_error < -0.3:
                    throttle, brake = 0.0, min(0.3, -0.15 * speed_error)
            requested_brake = brake
            if fault_active and args.fault == 'brake_delay': brake = 0.0
            vehicle.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=steer))
            if state != last_state:
                events.append({'event': 'state', 'state': state, 'sim_s': sim_t, 'frame': frame_id,
                               'progress_m': progress, 'speed_kmh': speed * 3.6})
                print(f'{sim_t:5.2f}s {state:6} progress={progress:5.1f}m speed={speed*3.6:4.1f}km/h', flush=True)
                last_state = state
            if state == 'WAIT':
                stopped = True
            if stopped and not hazard and speed > 1.0:
                resumed = True
            nearest_estimate = min((d['estimated_distance_m'] for d in hazard_boxes), default=None)
            rows.append({'frame': frame_id, 'camera_frame': frame.frame, 'sim_s': sim_t,
                         'progress_m': progress, 'cross_track_m': cross_track, 'speed_kmh': speed * 3.6,
                         'throttle': throttle, 'brake': brake, 'steer': steer, 'state': state, 'instance_mask_frame': mask_frame.frame,
                         'requested_brake': requested_brake, 'raw_hazard': raw_hazard, 'motion_hazard':motion_hazard, 'other_gt_longitudinal_m_eval_only': other_longitudinal,
                         'other_gt_lateral_m_eval_only': other_lateral, 'hazard': hazard, 'hazard_count': len(hazard_boxes), 'detections': len(detections),
                         'hazard_distance_estimate_m': nearest_estimate, 'yolo_wall_ms': inference_ms,
                         'pedestrian_gt_center_distance_m_eval_only': gt_distance,
                         'pedestrian_gt_lateral_m_eval_only': gt_lateral})
            annotated = result.plot()
            if args.oracle:
                annotated = bgr.copy()
                for obj in visible_truth:
                    x1,y1,x2,y2 = [int(v) for v in obj['box']]
                    cv2.rectangle(annotated,(x1,y1),(x2,y2),(0,200,255),2)
            canvas = np.zeros((HEIGHT + 96, WIDTH, 3), dtype=np.uint8)
            canvas[:HEIGHT] = annotated
            color = (70, 220, 70) if state in ('CRUISE', 'GOAL') else (40, 180, 255)
            cv2.putText(canvas, f'{args.scenario_id} | {args.weather} | {state} | sim {sim_t:.2f}s',
                        (12, HEIGHT + 26), cv2.FONT_HERSHEY_SIMPLEX, .62, color, 2)
            cv2.putText(canvas, f'{speed*3.6:.1f} km/h | progress {progress:.1f}/70m | brake {brake:.1f}',
                        (12, HEIGHT + 55), cv2.FONT_HERSHEY_SIMPLEX, .60, (240, 240, 240), 1)
            caption = 'ORACLE MASK -> control | DIAGNOSTIC ONLY' if args.oracle else 'YOLO -> control | raw RGB + independent mask labels saved every 0.5 sim seconds'
            cv2.putText(canvas, caption,
                        (12, HEIGHT + 81), cv2.FONT_HERSHEY_SIMPLEX, .48, (180, 180, 180), 1)
            writer.write(canvas)
            key = 'start' if step == 0 else ('goal' if reached else ('resumed' if resumed else state.lower()))
            if key not in saved_keys:
                cv2.imwrite(str(out / 'keyframes' / f'{len(saved_keys):02d}_{key}.jpg'), canvas)
                cv2.imwrite(str(out / 'keyframes' / f'{len(saved_keys):02d}_{key}_raw.jpg'), bgr)
                saved_keys.add(key)
            if args.scenario == 'stationary_vehicle' and state == 'WAIT':
                waiting_rows = [r for r in rows[-20:] if r['state'] == 'WAIT']
                if len(waiting_rows) == 20 and other_longitudinal is not None and other_longitudinal > 3:
                    status = 'safe_stop'
                    break
            if reached:
                status = 'completed'
                break
            if collisions:
                status = 'collision'
                break
            if abs(cross_track) > 2.0:
                status = 'left_route'
                break
        else:
            status = 'timeout'
        # Flush collision callbacks for the last applied control without changing the result log.
        vehicle.apply_control(carla.VehicleControl(brake=1.0))
        world.tick()
        if collisions:
            status = 'collision'
    except Exception as exc:
        error, status = repr(exc), 'error'
        raise
    finally:
        wall_elapsed = time.perf_counter() - wall_start if wall_start is not None else None
        if writer is not None:
            writer.release()
        for actor in reversed(actors):
            try:
                if actor.is_alive:
                    if hasattr(actor, 'stop'):
                        actor.stop()
                    actor.destroy()
            except RuntimeError:
                pass
        world.apply_settings(original_settings)
        for filename, values in [('driving_log.csv', rows), ('detections.csv', box_rows)]:
            if values:
                with (out / filename).open('w', newline='', encoding='utf-8-sig') as handle:
                    csv_writer = csv.DictWriter(handle, fieldnames=list(values[0]))
                    csv_writer.writeheader()
                    csv_writer.writerows(values)
        save_json(out / 'events.json', events)
        save_json(out / 'collisions.json', collisions)
        save_json(out/'visibility_truth.json',truth_rows)
        save_json(out/'capture_manifest.json', {'status':status,'samples':capture_records,
            'label_source':'synchronized visible instance mask, never detector pseudo-labels',
            'split_policy':'UNASSIGNED development episodes; group complete runs before any future train/test split',
            'no_training_claim':'Post-training driving observations; not used to train either evaluated checkpoint.'})
        summary = {'perception_source': 'ORACLE_DIAGNOSTIC_ONLY' if args.oracle else 'YOLO_MODEL_WITH_EVAL_MASK', 'run_id': run_id, 'scenario_id': args.scenario_id, 'controller_variant': args.controller, 'scenario': args.scenario, 'weather': args.weather, 'status': status,
                   'success_reached_goal_without_collision': reached and not collisions and status == 'completed',
                   'reached_goal': reached, 'collision_events': len(collisions),
                   'task_success': (reached and not collisions and status == 'completed') or (status == 'safe_stop' and not collisions),
                   'task_expectation': 'sustained_stop_before_obstacle' if args.scenario == 'stationary_vehicle' else 'collision_free_route_completion',
                   'pedestrian_crossing_started': crossing_started, 'pedestrian_crossing_finished': crossing_finished,
                   'stopped_for_detection': stopped, 'resumed_after_stop': resumed,
                   'sim_duration_s': rows[-1]['sim_s'] if rows else 0,
                   'frames': len(rows), 'wall_duration_s': wall_elapsed,
                   'wall_processing_fps': len(rows) / wall_elapsed if wall_elapsed else None,
                   'mean_yolo_wall_ms': float(np.mean([r['yolo_wall_ms'] for r in rows])) if rows else None,
                   'max_cross_track_m': max((abs(r['cross_track_m']) for r in rows), default=None),
                   'minimum_pedestrian_center_distance_m_eval_only': min((r['pedestrian_gt_center_distance_m_eval_only']
                         for r in rows if r['pedestrian_gt_center_distance_m_eval_only'] is not None), default=None),
                   'error': error, 'output_directory': str(out)}
        save_json(out / 'summary.json', summary)
        print(json.dumps(summary, indent=2), flush=True)
    return 2 if summary['status'] == 'error' else 0


if __name__ == '__main__':
    raise SystemExit(main())
