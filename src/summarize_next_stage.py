"""Generate a portable batch summary. Injection labels used only for scoring,
never passed to the diagnostic rules. Development scores are not causal proof.
"""
import argparse
import json
from pathlib import Path

TRUTH={'detection_drop':'perception','geometry_bias':'perception',
       'hazard_clear':'hazard_decision','brake_delay':'control_execution'}

def score(cases):
    fault=[c for c in cases if c['fault']!='none']
    control=[c for c in cases if c['fault']=='none']
    unique=sum(len(c['suspects'])==1 for c in fault)
    correct=sum(c['suspects']==[TRUTH[c['fault']]] for c in fault)
    false=sum(bool(c['suspects']) for c in control)
    passing=[c for c in control if c.get('status') in ('completed','safe_stop')]
    passing_flags=sum(bool(c['suspects']) for c in passing)
    def ratio(a,b):return a/b if b else None
    return {'injected_cases':len(fault),'unique_cases':unique,'correct_unique_cases':correct,
        'overall_localization_accuracy':ratio(correct,len(fault)), 'single_module_coverage':ratio(unique,len(fault)),
        'conditional_accuracy':ratio(correct,unique),'noninjected_trials':len(control),
        'passing_control_trials':len(passing),'passing_controls_flagged':passing_flags,
        'passing_control_flag_rate':ratio(passing_flags,len(passing)),
        'control_flag_rate':ratio(false,len(control)),
        'caution':'geometry_bias shifts detector boxes before geometry, so it tests perception-to-geometry input corruption, not a faulty geometry formula. Control flag rate is not a false-alarm estimate without independently verified fault-free runs.'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,required=True);a=p.parse_args()
    rows=json.loads((a.batch/'results.json').read_text());cases=[]
    lines=['# Batch summary','','| Model | Interaction | Weather | Controller | Fault | Outcome | Suspects |','|---|---|---|---|---|---|---|']
    for r in rows:
        path=Path(r['run_directory'])
        if not path.is_absolute() and not path.exists():path=a.batch/path
        diag=json.loads((path/'diagnosis.json').read_text())
        suspects=diag['suspected_modules'];cases.append({**r,'suspects':suspects})
        lines.append('| '+' | '.join(str(r.get(k,'')) for k in ('model','family','weather','controller','fault','status'))+' | '+(', '.join(suspects) or 'undetermined')+' |')
    metrics=score(cases)
    (a.batch/'diagnosis_scores.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    lines+=['','These are development trials. Multiple suspects and abstentions remain in the overall-accuracy denominator.',
        'Safe stopping before a stationary obstacle is reported separately from route completion.','',
        '```json',json.dumps(metrics,indent=2),'```']
    (a.batch/'batch_summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(metrics))

if __name__=='__main__':main()
