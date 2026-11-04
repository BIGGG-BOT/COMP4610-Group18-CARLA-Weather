"""Audited mixed-weather pilot. Historical single-weather runs are comparators,
not update-budget-matched experiments. No test-driven checkpoint selection.
"""
import argparse
import csv
import json
from pathlib import Path
import time
import yaml
from train_weather_models import audit_dataset, sha, write_json, metric_result
from ultralytics import YOLO


def prepare(data, out):
    audit = audit_dataset(data)
    for split in ('train', 'val', 'test'):
        paths = []
        for weather in ('clear', 'rain'):
            paths += sorted((data / weather / 'images' / split).glob('*.jpg'))
        (out / f'{split}.txt').write_text('\n'.join(p.resolve().as_posix() for p in paths)+'\n', encoding='utf-8')
    spec = {'path': out.as_posix(), 'train': 'train.txt', 'val': 'val.txt', 'test': 'test.txt',
            'names': {0: 'vehicle', 1: 'pedestrian'}}
    (out/'mixed.yaml').write_text(yaml.safe_dump(spec), encoding='utf-8')
    for weather in ('clear', 'rain'):
        spec = {'path': (data/weather).as_posix(), 'train':'images/train', 'val':'images/val',
                'test':'images/test', 'names':{0:'vehicle',1:'pedestrian'}}
        (out/f'{weather}.yaml').write_text(yaml.safe_dump(spec), encoding='utf-8')
    return audit


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs',type=int,default=50)
    p.add_argument('--device',default='0')
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args(); out=a.output.resolve(); out.mkdir(parents=True,exist_ok=False)
    audit=prepare(a.dataset.resolve(),out)
    config=dict(epochs=a.epochs, patience=0,imgsz=640,batch=8,workers=0,device=a.device,
        cache=False,amp=True,seed=18,deterministic=True,optimizer='AdamW',lr0=.0005,lrf=.1,
        warmup_epochs=3,weight_decay=.0005,cos_lr=True,mosaic=.2,close_mosaic=10,scale=.2,
        translate=.05,fliplr=.5,hsv_h=.015,hsv_s=.2,hsv_v=.1,mixup=0.,copy_paste=0.,
        save=True,save_period=10,plots=True,verbose=False)
    record={'status':'prepared','dataset_audit':audit,'source_sha256':sha(a.weights),
        'training_config':config,'selection':'Ultralytics 8.3.40 fitness (0.1*mAP50+0.9*mAP50-95) on pooled balanced clear/rain validation; not the mean of two weather APs',
        'limitations':['Pilot: same epochs, more optimizer updates than historical single-weather runs.',
        'One seed; existing test images are historical, not an untouched confirmation set.',
        'Offline detection metrics do not establish improved driving safety.'],'test_results':[]}
    write_json(out/'experiment.json',record)
    (out/'trainer_snapshot.py').write_bytes(Path(__file__).read_bytes())
    if a.prepare_only:return
    t=time.time()
    try:
        record['status']='training';write_json(out/'experiment.json',record)
        model=YOLO(str(a.weights))
        def progress(trainer):
            write_json(out/'progress.json',{'epoch':trainer.epoch+1,'target_epochs':a.epochs,'elapsed_s':time.time()-t})
        model.add_callback('on_fit_epoch_end',progress)
        model.train(data=str(out/'mixed.yaml'),project=str(out),name='mixed',**config)
        run=Path(model.trainer.save_dir)
        with (run/'results.csv').open() as f: rows=list(csv.DictReader(f))
        if len(rows)!=a.epochs: raise RuntimeError('Incomplete training')
        best=run/'weights/best.pt'
        record.update(status='evaluating',epochs_completed=len(rows),best_sha256=sha(best),best=str(best))
        write_json(out/'experiment.json',record)
        for w in ('clear','rain'):
            res=YOLO(str(best)).val(data=str(out/f'{w}.yaml'),split='test',imgsz=640,batch=8,
                workers=0,device=a.device,classes=[0,1],conf=.001,iou=.7,max_det=300,plots=True,
                project=str(out/'evaluation'),name=f'mixed_on_{w}',verbose=False)
            record['test_results'].append({'model':'mixed_finetuned','test_weather':w,**metric_result(res)})
            write_json(out/'experiment.json',record)
        record.update(status='complete',elapsed_s=time.time()-t)
    except Exception as e:
        record.update(status='error',error=repr(e));raise
    finally: write_json(out/'experiment.json',record)

if __name__=='__main__': main()
