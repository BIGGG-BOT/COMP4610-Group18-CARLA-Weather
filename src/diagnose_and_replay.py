"""Automatic triage plus one-module diagnostic substitution for natural failures.
Requires CARLA, must run sequentially after other experiments. Ground truth is
explicitly restricted to the oracle intervention, never deployed as a detector.
"""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
from diagnose_run import analyze,load_csv

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    summary=json.loads((a.run/'summary.json').read_text());config=json.loads((a.run/'config.json').read_text())
    diag=analyze(load_csv(a.run/'driving_log.csv'),load_csv(a.run/'detections.csv'),json.loads((a.run/'collisions.json').read_text()))
    report={'triage':diag,'intervention':'not_run','conclusion':'undetermined'}
    def save(): (a.output/'diagnostic_workflow.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    save()
    if not summary['collision_events']:
        report['reason']='No collision in source trial; triage retained, causal replay not triggered.';save();return
    if config.get('fault_injection',{}).get('type','none')!='none':
        report['reason']='This causal replay entry is for natural failures; score injected trials separately.';save();return
    if hashlib.sha256(a.weights.read_bytes()).hexdigest()!=config['detector']['sha256']:
        raise RuntimeError('Checkpoint differs from failed trial')
    snapshot=(a.run/'runner_snapshot.py').read_bytes()
    if hashlib.sha256(snapshot).hexdigest()!=config['script_sha256']:
        raise RuntimeError('Source runner snapshot integrity failed')
    current=(ROOT/'run_extended_scenarios.py').read_bytes()
    if current.replace(b'\r\n',b'\n')!=snapshot.replace(b'\r\n',b'\n'):
        raise RuntimeError('Reference runner changed beyond line endings; preserve matched protocol before intervention')
    def replay(script,name):
        out=a.output/name
        cmd=[sys.executable,str(ROOT/script),'--weights',str(a.weights.resolve()),'--scenario',config['scenario'],
            '--weather',config['weather'],'--speed',str(config['target_speed_kmh']),
            '--scenario-id',config['scenario_id'],'--seed',str(config['seed']),
            '--controller',config['controller']['variant'],'--timeout',str(config['timeout_sim_s']),
            '--output-root',str(out)]
        with (a.output/(name+'.log')).open('w',encoding='utf-8') as f:
            subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
        file=next(out.glob('*/summary.json'));return json.loads(file.read_text()),str(file.parent)
    ref,refpath=replay('run_extended_scenarios.py','reference_replay')
    report['reference_replay']={'status':ref['status'],'run':refpath};save()
    if not ref['collision_events']:
        report['reason']='Original collision did not reproduce; no unique causal conclusion.';save();return
    if 'perception' not in diag['suspected_modules']:
        report['reason']='No perception candidate in triage; retain other suspects for separate interventions.';save();return
    oracle,oraclepath=replay('run_oracle_intervention.py','visible_box_substitution')
    report.update(intervention='visible_instance_boxes_only',oracle_replay={'status':oracle['status'],'run':oraclepath},
        conclusion='perception_output_contributes_in_this_configuration' if not oracle['collision_events'] else 'perception_replacement_alone_did_not_prevent_collision',
        limits='One matched replay and one substitution provide local intervention evidence, not a globally unique root cause or a deployable truth-based repair.')
    save();print(json.dumps(report,indent=2))

if __name__=='__main__':main()
