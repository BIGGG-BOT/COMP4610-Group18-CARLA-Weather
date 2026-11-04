"""Sequential paired experiments. Simulation failures remain results; runtime errors stop.
Use after training, with CARLA running. Never runs training and simulator together.
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
FAMILIES=['pedestrian','stationary_vehicle','lead_brake','cut_in','vehicle_crossing']
WEATHERS=['ClearNoon','HardRainNoon']

def main():
    p=argparse.ArgumentParser();p.add_argument('--original',type=Path,required=True)
    p.add_argument('--mixed',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--smoke',action='store_true');p.add_argument('--fault-trials',action='store_true')
    p.add_argument('--repair-cases',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cases=[]
    for name,weight in [('original',a.original)]+([('mixed',a.mixed)] if a.mixed else []):
        for family in FAMILIES:
            for weather in WEATHERS[:1] if a.smoke else WEATHERS:
                cases.append((name,weight,family,weather,'reference','none','S01'))
    if a.fault_trials:
        # Sources are intentionally hidden from diagnose_run, which never reads config.
        for fault in ['detection_drop','geometry_bias','hazard_clear','brake_delay']:
            cases.append(('original',a.original,'stationary_vehicle','HardRainNoon','reference',fault,'S01'))
    if a.repair_cases:
        for weather in WEATHERS:
            for controller in ['reference','hold']:
                cases.append(('original',a.original,'pedestrian',weather,controller,'none','S04'))
    results=[]
    for idx,(model,weights,family,weather,controller,fault,setting) in enumerate(cases):
        case=a.output/f'{idx:03d}_{model}_{family}_{weather}_{fault}'
        cmd=[sys.executable,str(ROOT/'run_extended_scenarios.py'),'--weights',str(weights.resolve()),
            '--scenario',family,'--weather',weather,'--controller',controller,'--output-root',str(case),
            '--fault',fault,'--fault-start','2.0','--fault-duration','13.0','--scenario-id',setting]
        with (a.output/f'{idx:03d}.log').open('w',encoding='utf-8') as f:
            rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
        summaries=list(case.glob('*/summary.json'))
        if rc or len(summaries)!=1: raise RuntimeError(f'Runtime failed: {case}. See log; no passing result fabricated.')
        run=summaries[0].parent; s=json.loads(summaries[0].read_text())
        if s['status']=='error':raise RuntimeError(s['error'])
        subprocess.run([sys.executable,str(ROOT/'diagnose_run.py'),'--run',str(run)],check=True,stdout=subprocess.DEVNULL)
        result={'model':model,'family':family,'weather':weather,'controller':controller,'fault':fault,'crossing_setting':setting,
            'status':s['status'],'collision':bool(s['collision_events']), 'task_success':s['task_success'],
            'route_completed':s['success_reached_goal_without_collision'],'run_directory':str(run.resolve())}
        results.append(result)
        (a.output/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        with (a.output/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(result));w.writeheader();w.writerows(results)
        print(f'{idx+1}/{len(cases)} {model} {family} {weather} {fault}: {s["status"]}',flush=True)

if __name__=='__main__':main()
