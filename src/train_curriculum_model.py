"""Train one weather-unified detector with new side/near/truncation curriculum.
Retain old training/validation partitions. Never use Town03 test for selection.
"""
import argparse,csv,json,hashlib,time,math
from pathlib import Path
import yaml
from ultralytics import YOLO
from train_weather_models import metric_result

def save(p,x):p.write_text(json.dumps(x,indent=2),encoding='utf-8')
def main():
    p=argparse.ArgumentParser()
    for n in ['base','curriculum','weights','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true',help='Audit hashes and write configuration without training')
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    new=json.loads((a.curriculum/'manifest.json').read_text());lists={s:[] for s in ['train','val','test']}
    seen={s:set() for s in lists}
    for r in new:
        # Resolve from the supplied dataset root, not another machine's manifest paths.
        paths={key:(a.curriculum/kind/r['split']/(r['stem']+ext)).resolve()
               for key,kind,ext in [('image','images','.jpg'),('label','labels','.txt')]}
        for key in ['image','label']:
            assert hashlib.sha256(paths[key].read_bytes()).hexdigest()==r[key+'_sha256']
        lists[r['split']].append(paths['image'].as_posix());seen[r['split']].add(r['group'])
    assert all(not seen[x]&seen[y] for x in seen for y in seen if x!=y)
    counts={s:len(v) for s,v in lists.items()}
    for split in ['train','val']:
        for w in ['clear','rain']:lists[split]+=[p.resolve().as_posix() for p in sorted((a.base/w/'images'/split).glob('*.jpg'))]
    for split,v in lists.items():(out/(split+'.txt')).write_text('\n'.join(v)+'\n',encoding='utf-8')
    spec={'path':out.as_posix(),'train':'train.txt','val':'val.txt','test':'test.txt','names':{0:'vehicle',1:'pedestrian'}}
    (out/'curriculum.yaml').write_text(yaml.safe_dump(spec),encoding='utf-8')
    config=dict(epochs=50,patience=0,imgsz=640,batch=8,workers=0,device=0,cache=False,amp=True,
        seed=18,deterministic=True,optimizer='AdamW',lr0=.0005,lrf=.1,warmup_epochs=3,
        weight_decay=.0005,cos_lr=True,mosaic=.2,close_mosaic=10,scale=.2,translate=.05,
        fliplr=.5,hsv_h=.015,hsv_s=.2,hsv_v=.1,mixup=0.,copy_paste=0.,freeze=10,
        save=True,save_period=10,plots=True,verbose=False)
    record={'status':'training','config':config,'base_replay_train':760,'new_counts':counts,
        'total_counts':{k:len(v) for k,v in lists.items()},'weights_source_sha256':hashlib.sha256(a.weights.read_bytes()).hexdigest(),
        'selection':'default fitness on combined validation, never Town03 test',
        'reason':'Side/near/cropped positives plus old replay; freeze first10 layers to preserve pretrained features.',
        'test_results':[]}
    if a.prepare_only:
        record['status']='prepared_only';save(out/'experiment.json',record)
        print(json.dumps(record,indent=2));return
    (out/'trainer_snapshot.py').write_bytes(Path(__file__).read_bytes())
    save(out/'experiment.json',record);t=time.time();model=YOLO(str(a.weights))
    def progress(trainer):save(out/'progress.json',{'epoch':trainer.epoch+1,'epochs':50,'elapsed_s':time.time()-t})
    model.add_callback('on_fit_epoch_end',progress)
    try:
        model.train(data=str(out/'curriculum.yaml'),project=str(out),name='curriculum',**config)
        run=Path(model.trainer.save_dir);rows=list(csv.DictReader((run/'results.csv').open()))
        assert len(rows)==50 and all(math.isfinite(float(v)) for r in rows for v in r.values())
        best=run/'weights/best.pt';record.update(status='evaluating',epochs_completed=50,best=str(best),best_sha256=hashlib.sha256(best.read_bytes()).hexdigest())
        save(out/'experiment.json',record)
        for name,specfile in [('clear',a.base/'clear.yaml'),('rain',a.base/'rain.yaml'),('Town03_confirmation',out/'curriculum.yaml')]:
            result=YOLO(str(best)).val(data=str(specfile.resolve()),split='test',imgsz=640,batch=8,workers=0,device=0,
                classes=[0,1],conf=.001,iou=.7,max_det=300,plots=True,project=str(out/'evaluation'),name=name,verbose=False)
            record['test_results'].append({'test_set':name,**metric_result(result)});save(out/'experiment.json',record)
        record.update(status='complete',elapsed_s=time.time()-t)
    except Exception as e:record.update(status='error',error=repr(e));raise
    finally:save(out/'experiment.json',record)

if __name__=='__main__':main()
