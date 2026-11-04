"""Audit complete runs and four-model evaluation, preserve original evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,required=True);a=p.parse_args()
    results=json.loads((a.batch/'results.json').read_text());issues=[]
    for result in results:
        run=Path(result['run_directory']);config=json.loads((run/'config.json').read_text())
        summary=json.loads((run/'summary.json').read_text())
        with (run/'driving_log.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        if len(rows)!=summary['frames']:issues.append(str(run)+': frame count mismatch')
        if any(r['frame']!=r['camera_frame'] for r in rows):issues.append(str(run)+': sensor desync')
        if any(int(y['frame'])-int(x['frame'])!=1 for x,y in zip(rows,rows[1:])):issues.append(str(run)+': skipped simulation frames')
        digest=hashlib.sha256((run/'runner_snapshot.py').read_bytes()).hexdigest()
        if digest!=config['script_sha256']:issues.append(str(run)+': runner hash mismatch')
        expected=0 if result['weather']=='ClearNoon' else 100
        if abs(config['weather_parameters']['precipitation']-expected)>0.01:issues.append(str(run)+': weather mismatch')
        if not config.get('weather_verified_after_settling'):issues.append(str(run)+': weather not verified')
        if not (run/'diagnosis.json').exists():issues.append(str(run)+': missing diagnosis')
    report={'status':'passed' if not issues else 'failed','trials':len(results),'issues':issues,
        'checks':['summary frame counts','RGB frame synchronization','continuous frames','runner hash','weather readback','diagnosis existence'],
        'limits':'Does not verify naturalistic scenario quality or causal diagnosis accuracy.'}
    (a.batch/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report))
    if issues:raise SystemExit(1)

if __name__=='__main__':main()
