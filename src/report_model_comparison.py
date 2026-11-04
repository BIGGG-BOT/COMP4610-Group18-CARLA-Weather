"""Portable reporting for the 120-trial protocol. No CARLA/GPU required.
Runtime errors cause a failed audit rather than silently shrinking denominators.
"""
import argparse,csv,hashlib,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();rows=json.loads((a.batch/'results.json').read_text())
    if len(rows)!=120 or len({r['case_id'] for r in rows})!=120:raise RuntimeError('Expected exactly 120 unique trial results')
    if any(r['status']=='error' for r in rows):raise RuntimeError('Unresolved runtime errors; resume before reporting')
    a.output.mkdir(parents=True,exist_ok=True);issues=[];metrics=[]
    for r in rows:
        path=Path(r['run_directory'])
        if not path.exists():path=a.batch/path
        config=json.loads((path/'config.json').read_text());summary=json.loads((path/'summary.json').read_text())
        with (path/'driving_log.csv').open(encoding='utf-8-sig') as f:log=list(csv.DictReader(f))
        if len(log)!=summary['frames'] or any(x['frame']!=x['camera_frame'] for x in log):issues.append(r['case_id']+': frame audit')
        if hashlib.sha256((path/'runner_snapshot.py').read_bytes()).hexdigest()!=config['script_sha256']:issues.append(r['case_id']+': snapshot hash')
        if config['target_speed_kmh']!=r['speed_kmh']:issues.append(r['case_id']+': speed')
        if abs(config['weather_parameters']['precipitation']-(0 if r['weather']=='ClearNoon' else 100))>.01:issues.append(r['case_id']+': weather')
    audit={'status':'passed' if not issues else 'failed','trials':len(rows),'issues':issues}
    (a.output/'validation.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    if issues:raise RuntimeError('Run audit failed; inspect validation.json')
    models=['original','clear','rain','mixed'];weathers=['ClearNoon','HardRainNoon']
    for m in models:
        for w in weathers:
            group=[r for r in rows if r['model']==m and r['weather']==w]
            if len(group)!=15:raise RuntimeError('Expected 15 trials per model/weather')
            metrics.append({'model':m,'weather':w,'trials':len(group),'collisions':sum(r['collision'] for r in group),
                'task_successes':sum(r['task_success'] for r in group),'route_completions':sum(r['route_completed'] for r in group),
                'safe_stops':sum(r['status']=='safe_stop' for r in group),'timeouts':sum(r['status']=='timeout' for r in group)})
    (a.output/'summary.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    lines=['# 四模型驾驶比较','','同一混合模型用于晴雨，其他三个模型仅作对照。120次是驾驶测试，不是驾驶控制训练。','',
        '| 模型 | 天气 | 运行 | 碰撞 | 任务成功 | 到达 | 安全停车 | 超时 |','|---|---|---:|---:|---:|---:|---:|---:|']
    for r in metrics:lines.append('| '+' | '.join(str(r[k]) for k in ['model','weather','trials','collisions','task_successes','route_completions','safe_stops','timeouts'])+' |')
    lines+=['','![Comparison](comparison.png)','','当前reference路线完成门限为70米路线进度达到68米且无碰撞。静止车任务要求连续20个采样点速度低于0.2m/s、目标纵向距离大于3米且无碰撞；停车任务与到达终点单列。提案拟定的98%加终点距离标准尚未统一到本轮代码。三个速度设置仍共用道路，不是120条独立道路。推理效率需关闭CARLA后单独同步测量。']
    (a.output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained');x=np.arange(4)
    for j,w in enumerate(weathers):
        for ax,key,title in [(axes[0],'collisions','Collision rate (%)'),(axes[1],'task_successes','Task success (%)')]:
            values=[next(r[key]/r['trials']*100 for r in metrics if r['model']==m and r['weather']==w) for m in models]
            bars=ax.bar(x+(j-.5)*.35,values,.35,label=['Clear','Rain'][j]);ax.bar_label(bars,fmt='%.1f',padding=2)
            ax.set_xticks(x,models);ax.set_ylim(0,115);ax.set_title(title);ax.spines[['top','right']].set_visible(False)
    axes[0].legend();fig.savefig(a.output/'comparison.png',dpi=160);plt.close(fig)
    print(json.dumps(audit))

if __name__=='__main__':main()
