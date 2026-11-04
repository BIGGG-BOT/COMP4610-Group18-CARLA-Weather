"""Four detector comparators, ONE final mixed detector. Driving evaluation,
not training a driving policy. Three distinct speeds, not cosmetic seed repeats.
Uses an isolated Python process per trial to release native CUDA/CARLA resources.
CARLA trials remain sequential and fully logged. Resume preserves completed cases.
"""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import csv
import gc
import json
from pathlib import Path
import sys
import time
import traceback
import subprocess
import hashlib

def main():
    p=argparse.ArgumentParser()
    for name in ['original','clear','rain','mixed']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--resume',action='store_true')
    p.add_argument('--limit-new-trials',type=int,default=0,help='Chunk size for an owned-server supervisor; 0 means all')
    a=p.parse_args();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=a.resume)
    runner=Path(__file__).resolve().parent/'run_extended_scenarios.py'
    from diagnose_run import analyze,load_csv
    families=['pedestrian','stationary_vehicle','lead_brake','cut_in','vehicle_crossing']
    weather=['ClearNoon','HardRainNoon'];speeds=[10,15,20]
    model_paths={n:getattr(a,n).resolve() for n in ['original','clear','rain','mixed']}
    design={'models':{n:str(x) for n,x in model_paths.items()},'final_deployed_model':'mixed',
        'comparators':['original','clear','rain'],'families':families,'weather':weather,'target_speeds_kmh':speeds,
        'controller':'reference','total_planned_trials':120,'seed':18,
        'interpretation':'Three distinct ego-speed settings on the same road, not independent towns or random-seed replicates.'}
    results=json.loads((a.output/'results.json').read_text()) if a.resume and (a.output/'results.json').exists() else []
    if results and (a.output/'design.json').exists():
        previous=json.loads((a.output/'design.json').read_text())
        for key in ['families','weather','target_speeds_kmh','controller','total_planned_trials','seed']:
            if previous.get(key)!=design[key]:raise RuntimeError('Experiment design changed; start a new output directory')
    checked=set()
    for old in results:
        if old['status']=='error' or old['model'] in checked:continue
        evidence=Path(old['run_directory'])
        if not evidence.exists():raise RuntimeError('Previous run evidence missing; restore folders before resume')
        cfg=json.loads((evidence/'config.json').read_text())
        snap=(evidence/'runner_snapshot.py').read_bytes()
        if hashlib.sha256(snap).hexdigest()!=cfg['script_sha256']:raise RuntimeError('Previous snapshot integrity failed')
        if snap.replace(b'\r\n',b'\n')!=runner.read_bytes().replace(b'\r\n',b'\n'):
            raise RuntimeError('Reference runner changed; use a new output directory for a new protocol')
        if hashlib.sha256(model_paths[old['model']].read_bytes()).hexdigest()!=cfg['detector']['sha256']:
            raise RuntimeError('Model changed; use a new output directory instead of mixing checkpoints')
        checked.add(old['model'])
    (a.output/'design.json').write_text(json.dumps(design,indent=2),encoding='utf-8')
    done={r['case_id'] for r in results if r['status']!='error'}
    new_trials=0
    for name,weights in model_paths.items():
        for family in families:
            for w in weather:
                for speed in speeds:
                    cid=f'{name}_{family}_{w}_{speed}kmh'
                    if cid in done:continue
                    parent=a.output/cid;before=set(parent.glob('*/summary.json'))
                    args=[sys.executable,str(runner),'--weights',str(weights),'--scenario',family,
                        '--weather',w,'--speed',str(speed),'--controller','reference','--output-root',str(parent)]
                    started=time.time();old_argv=sys.argv
                    with (a.output/f'{cid}.log').open('a',encoding='utf-8') as log:
                        try:
                            subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
                            paths=set(parent.glob('*/summary.json'))-before
                            if len(paths)!=1:raise RuntimeError('Missing or ambiguous run evidence')
                            run=next(iter(paths)).parent;s=json.loads((run/'summary.json').read_text())
                            t=time.perf_counter()
                            diag=analyze(load_csv(run/'driving_log.csv'),load_csv(run/'detections.csv'),json.loads((run/'collisions.json').read_text()))
                            diag['analysis_wall_s']=time.perf_counter()-t
                            (run/'diagnosis.json').write_text(json.dumps(diag,indent=2),encoding='utf-8')
                            row={'case_id':cid,'model':name,'family':family,'weather':w,'speed_kmh':speed,
                                'status':s['status'],'collision':bool(s['collision_events']),
                                'task_success':s['task_success'],'route_completed':s['success_reached_goal_without_collision'],
                                'mean_yolo_wall_ms':s['mean_yolo_wall_ms'],'run_directory':str(run)}
                        except Exception as e:
                            traceback.print_exc(file=log)
                            row={'case_id':cid,'model':name,'family':family,'weather':w,'speed_kmh':speed,
                                'status':'error','collision':None,'task_success':False,'route_completed':False,
                                'mean_yolo_wall_ms':None,'run_directory':str(parent),'error':repr(e)}
                        finally:sys.argv=old_argv
                    results=[r for r in results if r['case_id']!=cid]+[row]
                    (a.output/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
                    keys=['case_id','model','family','weather','speed_kmh','status','collision','task_success','route_completed','mean_yolo_wall_ms','run_directory','error']
                    with (a.output/'results.csv').open('w',newline='',encoding='utf-8-sig') as f:
                        wr=csv.DictWriter(f,fieldnames=keys);wr.writeheader();wr.writerows(results)
                    print(f'{len(results)}/120 {cid}: {row["status"]} ({time.time()-started:.1f}s)',flush=True)
                    gc.collect()
                    new_trials+=1
                    if row['status']=='error':return 1
                    if a.limit_new_trials and new_trials>=a.limit_new_trials:return 0
    print('COMPARISON COMPLETE; runtime errors:',sum(r['status']=='error' for r in results),flush=True)
    return 0

if __name__=='__main__':raise SystemExit(main())
