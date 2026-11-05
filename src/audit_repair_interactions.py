"""Check that claimed successful drives actually exercised the scripted interaction."""
import argparse,csv,json
from pathlib import Path
from score_repair_results import resolve_run


def audit(batch, partial=False):
    results=json.loads((batch/'results.json').read_text());checks=[]
    for r in results:
        if r['status']=='error' or not r['task_success'] or r['case'].get('oracle') or r['case'].get('fault','none')!='none':continue
        run=resolve_run(batch,r);family=r['case']['scenario']
        cfg=json.loads((run/'config.json').read_text());events=json.loads((run/'events.json').read_text())
        with (run/'driving_log.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        if family=='pedestrian':
            direction=cfg['scenario_spec']['direction']
            lateral=[float(x['pedestrian_gt_lateral_m_eval_only'])*direction for x in rows]
            detail={'first_directed_lateral_m':lateral[0],'maximum_directed_lateral_m':max(lateral),
                    'trigger_logged':any(e['event']=='crossing_started' for e in events)}
            ok=lateral[0]<-2 and max(lateral)>1.5 and detail['trigger_logged']
        else:
            lateral=[float(x['other_gt_lateral_m_eval_only']) for x in rows]
            world_x=[float(x['other_gt_longitudinal_m_eval_only'])+float(x['progress_m']) for x in rows]
            detail={'first_lateral_m':lateral[0],'minimum_lateral_m':min(lateral),'maximum_lateral_m':max(lateral),
                    'target_longitudinal_span_m':max(world_x)-min(world_x)}
            if family=='stationary_vehicle':
                ok=r['status']=='safe_stop' and detail['target_longitudinal_span_m']<1
            elif family=='cut_in':
                ok=lateral[0]>2.5 and min(map(abs,lateral))<1.15
            elif family=='vehicle_crossing':
                ok=lateral[0]<-5 and max(lateral)>1.5
            elif family=='lead_brake':
                start=next((e['sim_s'] for e in events if e['event']=='lead_brake_started'),None)
                held=[v for v,row in zip(world_x,rows) if start is not None and start+.3<=float(row['sim_s'])<start+2.8]
                span=max(held)-min(held) if held else None
                detail.update(trigger_s=start,brake_plateau_span_m=span)
                ok=start is not None and len(held)>30 and span<1 and detail['target_longitudinal_span_m']>5
            else:raise RuntimeError('Unknown family '+family)
        checks.append({'case_id':r['case_id'],'family':family,'interaction_observed':ok,**detail})
    if not partial:
        assert len(checks)==len(results),'Final ordinary full matrix requires all task successes'
    return {'batch':batch.name,'checked':len(checks),'observed':sum(c['interaction_observed'] for c in checks),
            'checks':checks,'scope':'Independent actor-state observations validate scenario engagement; never controller inputs.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,required=True);p.add_argument('--output',type=Path)
    p.add_argument('--partial',action='store_true');a=p.parse_args();record=audit(a.batch,a.partial)
    if a.output:a.output.write_text(json.dumps(record,indent=2))
    print(record['batch'],record['observed'],'/',record['checked'],'interactions observed')
    for c in record['checks']:
        if not c['interaction_observed']:print(c)
    assert record['observed']==record['checked']


if __name__=='__main__':main()
