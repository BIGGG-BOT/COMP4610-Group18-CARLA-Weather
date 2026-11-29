"""Select physically feasible Town03 routes without running a model or controller.

The same 70m route geometry and actor placements as the driving runner are used.
Reject obstructed spawns or interactions before any driving outcome is observed.
"""
import argparse,json,math,socket,subprocess,time
from pathlib import Path
import carla


def routes(road):
    for index,spawn in enumerate(road.get_spawn_points()):
        first=road.get_waypoint(spawn.location)
        if first.is_junction:continue
        points=[first]
        for _ in range(35):
            nexts=points[-1].next(2.)
            if len(nexts)!=1:break
            nxt=nexts[0];delta=(nxt.transform.rotation.yaw-first.transform.rotation.yaw+180)%360-180
            if nxt.is_junction or abs(delta)>3 or nxt.lane_id!=first.lane_id:break
            points.append(nxt)
        if len(points)==36:yield index,spawn,first


def validate(world,spawn,waypoint,stationary_only=False,families=None):
    origin=waypoint.transform.location;forward=waypoint.transform.get_forward_vector();right=waypoint.transform.get_right_vector()
    library=world.get_blueprint_library();result={}
    ego=world.try_spawn_actor(library.find('vehicle.tesla.model3'),spawn)
    if ego is None:return {'ego':{'ok':False,'reason':'spawn collision'}}
    ego.apply_control(carla.VehicleControl(brake=1.))
    try:
        for family in (families if families is not None else ['stationary_vehicle'] if stationary_only else ['pedestrian','stationary_vehicle','lead_brake','cut_in','vehicle_crossing']):
            ped=family=='pedestrian';cross=family=='vehicle_crossing';cut=family=='cut_in';lead=family=='lead_brake'
            lat=-3.2 if ped else -8. if cross else 3.5 if cut else 0.
            longitudinal=24. if cut or lead else 34.
            loc=origin+forward*longitudinal+right*lat
            loc.z=origin.z+.1 if ped else spawn.location.z+.1
            blueprint=library.find('walker.pedestrian.0001' if ped else 'vehicle.audi.a2')
            if ped and blueprint.has_attribute('is_invincible'):blueprint.set_attribute('is_invincible','false')
            actor=world.try_spawn_actor(blueprint,carla.Transform(loc,carla.Rotation(yaw=0. if ped else spawn.rotation.yaw+(90. if cross else 0.))))
            if actor is None:
                result[family]={'ok':False,'reason':'spawn collision'}
                break
            try:
                for _ in range(30):
                    actor.apply_control(carla.WalkerControl(speed=0.) if ped else carla.VehicleControl(brake=1.))
                    world.tick()
                laterals=[];longitudes=[];zs=[]
                for _ in range(165 if ped else 150 if cross else 190 if cut else 90 if lead else 30):
                    if ped:actor.apply_control(carla.WalkerControl(direction=right,speed=1.))
                    else:
                        actor.apply_control(carla.VehicleControl(brake=0. if cross or cut or lead else 1.))
                        if cross:actor.set_target_velocity(right*2.)
                        if cut or lead:
                            delta=actor.get_location()-origin;current=delta.x*right.x+delta.y*right.y
                            actor.set_target_velocity(forward*2.+right*(-1. if cut and current>.1 else 0.))
                    world.tick();current=actor.get_location();delta=current-origin
                    laterals.append(delta.x*right.x+delta.y*right.y)
                    longitudes.append(delta.x*forward.x+delta.y*forward.y);zs.append(current.z-origin.z)
                ok=max(laterals)>3.1 if ped else max(laterals)>2.0 if cross else min(map(abs,laterals))<1.15 if cut else longitudes[-1]-longitudes[0]>6. if lead else max(longitudes)-min(longitudes)<1.
                ok=ok and min(zs)>-1. and max(zs)<2.5
                result[family]={'ok':ok,'initial_lateral_m':laterals[0],'last_lateral_m':laterals[-1],
                    'max_lateral_m':max(laterals),'longitudinal_span_m':max(longitudes)-min(longitudes),
                    'relative_z_m':[min(zs),max(zs)]}
                if not ok:break
            finally:
                actor.destroy();world.tick()
    finally:
        ego.destroy();world.tick()
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--server-exe',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    with socket.socket() as s:assert s.connect_ex(('127.0.0.1',2000))!=0,'Existing CARLA server occupied RPC port'
    info=subprocess.STARTUPINFO();info.dwFlags|=subprocess.STARTF_USESHOWWINDOW;info.wShowWindow=0
    server=subprocess.Popen([str(a.server_exe),'-quality-level=Epic','-RenderOffScreen','-nosound'],cwd=a.server_exe.parent,startupinfo=info)
    print('Owned preflight CARLA PID',server.pid,flush=True)
    try:
        for _ in range(100):
            try:
                client=carla.Client('127.0.0.1',2000);client.set_timeout(2)
                client.get_world();break
            except RuntimeError:time.sleep(1)
        else:raise RuntimeError('Preflight server not ready')
        print('Preflight RPC ready; loading Town03',flush=True)
        client.set_timeout(100);world=client.load_world('Town03');settings=world.get_settings()
        print('Town03 loaded; checking physical placements',flush=True)
        settings.synchronous_mode=True;settings.fixed_delta_seconds=.05;settings.no_rendering_mode=True;world.apply_settings(settings)
        candidates=list(routes(world.get_map()));tested=[];chosen=None;diagnostic=None
        for offset,(index,spawn,wp) in enumerate(candidates):
            if chosen and (wp.road_id==chosen['road_id'] or math.dist([spawn.location.x,spawn.location.y],chosen['xy'])<50.):continue
            checks=validate(world,spawn,wp,stationary_only=chosen is not None)
            entry={'route_offset':offset,'spawn_index':index,'road_id':wp.road_id,'lane_id':wp.lane_id,
                   'xy':[spawn.location.x,spawn.location.y],'checks':checks}
            tested.append(entry);print('Route',offset,'spawn',index,{k:v['ok'] for k,v in checks.items()},flush=True)
            if not all(v['ok'] for v in checks.values()):continue
            if chosen is None and len(checks)==5:chosen=entry
            elif chosen is not None and checks.get('stationary_vehicle',{}).get('ok'):
                diagnostic=entry;break
        result={'map':'Town03','confirmation_route':chosen,'diagnosis_route':diagnostic,'tested':tested,
            'scope':'Spawn/actor motion preflight only. Ego stationary; no YOLO, no candidate control or driving outcome used for route selection.'}
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2))
        assert chosen and diagnostic,'No physically valid distinct routes found; inspect preflight'
    finally:
        subprocess.run(['taskkill','/PID',str(server.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        server.wait(timeout=30)


if __name__=='__main__':main()
