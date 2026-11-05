"""Matched late-pedestrian case: real logged control, aligned at crossing trigger."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from verify_visible_misses import iou


def case(batch):
    rows=json.loads((batch/'results.json').read_text())
    selected=next(r for r in rows if r['case_id']=='pedestrian_S04_ClearNoon_15')
    run=batch/selected['case_id']/Path(selected['run_directory']).name
    cfg=json.loads((run/'config.json').read_text())
    events=json.loads((run/'events.json').read_text())
    trigger=next(e['sim_s'] for e in events if e['event']=='crossing_started')
    with (run/'driving_log.csv').open(encoding='utf-8-sig') as f:log=list(csv.DictReader(f))
    return run,cfg,trigger,log,selected['status']


def main():
    p=argparse.ArgumentParser()
    for n in ['baseline','repair','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();before=case(a.baseline);after=case(a.repair)
    assert before[-1]=='collision' and after[-1]=='completed'
    assert all(before[1][k]==after[1][k] for k in ['map','spawn_index','weather','scenario_id','target_speed_kmh','detector'])
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
    fig,axes=plt.subplots(2,1,figsize=(9.6,6.6),layout='constrained',sharex=True)
    for label,color,trial in [('旧行人规则','#b33b3b',before),('运动预测修复','#13798e',after)]:
        run,cfg,trigger,log,status=trial
        t=[float(r['sim_s'])-trigger for r in log]
        axes[0].plot(t,[float(r['speed_kmh']) for r in log],label=label,color=color,linewidth=2)
        if status=='collision':
            axes[0].scatter(t[-1],float(log[-1]['speed_kmh']),color=color,marker='x',s=80,label='碰撞，旧轨迹终止',zorder=5)
        else:
            start=next(float(r['sim_s'])-trigger for r in log if float(r['sim_s'])>=trigger and float(r['brake'])>=.5)
            axes[0].axvline(start,color=color,linestyle=':',label=f'修复制动 +{start:.2f} 秒')
    run,cfg,trigger,log,_=before
    truth=json.loads((run/'visibility_truth.json').read_text());boxes=defaultdict(list)
    with (run/'detections.csv').open(encoding='utf-8-sig') as f:
        for d in csv.DictReader(f):
            if d['class_name']=='pedestrian':boxes[int(d['frame'])].append(d)
    t=[];measured=[];estimated=[]
    for q in truth:
        t.append(q['sim_s']-trigger);measured.append(abs(q['target_lateral_m']))
        gt=max((d for d in q['visible_boxes'] if d['class_id']==1),key=lambda d:d['visible_pixels'],default=None)
        matches=[d for d in boxes[q['frame']] if gt and iou(gt['box'],[float(d[k]) for k in ['x1','y1','x2','y2']])>=.5]
        estimated.append(abs(float(max(matches,key=lambda d:float(d['confidence']))['estimated_lateral_m'])) if matches else float('nan'))
    axes[1].plot(t,measured,label='旧运行：独立横向真值',color='#555555')
    axes[1].plot(t,estimated,label='旧运行：匹配框估计（缺口为未匹配）',color='#b33b3b',linewidth=1.6)
    axes[1].axhline(1.9,color='#777777',linestyle='--',label='旧中心走廊 1.9 米')
    for ax in axes:
        ax.axvline(0,color='#888888',linestyle='--');ax.grid(alpha=.2);ax.legend(loc='upper right',fontsize=9)
    axes[0].set_ylabel('实际车速（km/h）');axes[1].set_ylabel('横向距离绝对值（m）')
    axes[1].set_xlabel('距行人触发的仿真时间（秒，0 为触发）');axes[1].set_xlim(-1,7)
    fig.suptitle('Town01 晴天 S04，15 km/h：同一模型、同一场景，改变行人危险判断')
    a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=180);plt.close(fig)


if __name__=='__main__':main()
