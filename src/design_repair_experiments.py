"""Write explicit stage designs; no simulation, training or model selection."""
import argparse
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NEW = ROOT / 'training_runs/curriculum_repair_20261105/curriculum/weights/best.pt'
OLD = ROOT / 'training_runs/mixed_weather_20261105/mixed/weights/best.pt'
TRAINING = ROOT / 'training_runs/curriculum_repair_20261105/experiment.json'
FAMILIES = ['pedestrian', 'stationary_vehicle', 'lead_brake', 'cut_in', 'vehicle_crossing']
WEATHERS = ['ClearNoon', 'HardRainNoon']


def case(cid, **kw):
    return dict(id=cid, weights=str(NEW), scenario='vehicle_crossing', weather='ClearNoon',
                speed=15, controller='footprint', map='Town01', **kw)


def main():
    global NEW, OLD, TRAINING
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--new',type=Path,default=NEW)
    p.add_argument('--old',type=Path,default=OLD)
    p.add_argument('--training-record',type=Path,default=TRAINING)
    p.add_argument('--candidate-controller',choices=['predictive','footprint'],default='predictive')
    p.add_argument('--town03-routes',type=Path,default=ROOT.parent/'results/repair/town03_route_preflight.json',help='Physical preflight record, selected without driving or model output')
    p.add_argument('--stages',nargs='+',choices=['ablation','development','confirmation','diagnosis'],default=['ablation','development','confirmation','diagnosis'])
    a = p.parse_args()
    routes=None
    if set(a.stages)&{'confirmation','diagnosis'}:
        if not a.town03_routes.is_file():p.error('Supply --town03-routes from preflight_town03_routes.py or the published results')
        routes=json.loads(a.town03_routes.read_text())
        assert routes['confirmation_route'] and routes['diagnosis_route']
    NEW, OLD, TRAINING = a.new.resolve(), a.old.resolve(), a.training_record.resolve()
    a.output.mkdir(parents=True, exist_ok=True)
    stages = {}
    cases = []
    for model, policy, weather, speed in itertools.product(['curriculum', 'old_mixed'], ['reference', 'footprint'], WEATHERS, [15, 20]):
        c = case(f'{model}_{policy}_{weather}_{speed}')
        c.update(weights=str(NEW if model == 'curriculum' else OLD), controller=policy, weather=weather, speed=speed)
        cases.append(c)
    stages['ablation'] = cases
    for stage, town, offset, seed in [('development', 'Town01', 0, 18), ('confirmation', 'Town03', routes['confirmation_route']['route_offset'] if routes else 0, 29)]:
        cases = []
        for family, weather, speed in itertools.product(FAMILIES, WEATHERS, [10, 15, 20]):
            c = case(f'{family}_{weather}_{speed}')
            c.update(scenario=family, weather=weather, speed=speed, map=town, controller=a.candidate_controller, **{'route-offset': offset, 'seed': seed})
            cases.append(c)
        for weather, speed in itertools.product(WEATHERS, [10, 15, 20]):
            c = case(f'pedestrian_S04_{weather}_{speed}')
            c.update(scenario='pedestrian', weather=weather, speed=speed, map=town, controller=a.candidate_controller,
                     **{'route-offset': offset, 'seed': seed, 'scenario-id': 'S04'})
            cases.append(c)
        stages[stage] = cases
    # Fault activation spans actual braking opportunities at both speeds.
    # Oracle isolates interface diagnosis from incidental detector failures.
    cases = []
    for source, weather, speed, fault in itertools.product(['oracle', 'model'], WEATHERS, [10, 20],
            ['none', 'detection_drop', 'geometry_bias', 'hazard_clear', 'brake_delay']):
        c = case(f'{source}_{weather}_{speed}_{fault}')
        c.update(scenario='stationary_vehicle', weather=weather, speed=speed, map='Town03', controller=a.candidate_controller,
                 oracle=source == 'oracle', **{'route-offset': routes['diagnosis_route']['route_offset'] if routes else 0, 'seed': 71, 'fault': fault,
                    'fault-start': 1.0 if speed == 20 else 2.0, 'fault-duration': 24.0})
        cases.append(c)
    stages['diagnosis'] = cases
    for stage, cases in stages.items():
        if stage not in a.stages:continue
        path = a.output / (stage + '.json')
        assert not path.exists(), 'Do not overwrite a design that may already have been executed'
        record = {'stage': stage, 'cases': cases, 'training_record': str(TRAINING),
            'interpretation': 'Closed-loop evaluation, not driving-policy training; oracle cases explicitly diagnostic only.',
            'completion': 'Historical 68/70m route completion; stationary vehicle task is sustained safe stop; no 98% claim.',
            'confirmation_rule': 'Run only after development review and freeze. Different map/route; seed alone is not independence.',
            'failure_policy': 'Keep every valid negative outcome. After any change, reserve a fresh independent confirmation design.'}
        if routes and stage in ('confirmation','diagnosis'):
            record['route_selection']={'method':routes['scope'],'selected':routes[stage+'_route']}
        path.write_text(json.dumps(record, indent=2), encoding='utf-8')
        print(stage, len(cases))


if __name__ == '__main__':
    main()
