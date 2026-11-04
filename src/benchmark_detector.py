"""Synchronized batch-1 latency benchmark; run with CARLA stopped.
Excludes disk reads and simulator/control work, includes CPU box transfer.
"""
import argparse,json,hashlib,random,time,gc
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics import YOLO

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True)
    for n in ['original','clear','rain','mixed']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    images=[]
    for w in ['clear','rain']:
        paths=sorted((a.dataset/w/'images/test').glob('*.jpg'))[:10]
        if len(paths)!=10:raise RuntimeError('Need ten test images per weather')
        images.extend([(str(p),cv2.imread(str(p))) for p in paths])
    if any(im is None for _,im in images):raise RuntimeError('Unreadable image')
    results=[]
    for n in ['original','clear','rain','mixed']:
        gc.collect();torch.cuda.empty_cache()
        path=getattr(a,n);model=YOLO(str(path))
        for _,im in images[:5]:model.predict(im,device=0,imgsz=640,conf=.35,classes=[0,1],verbose=False)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();samples=[]
        order=list(range(20))*3;random.Random(18).shuffle(order)
        for idx in order:
            torch.cuda.synchronize();t=time.perf_counter()
            r=model.predict(images[idx][1],device=0,imgsz=640,conf=.35,classes=[0,1],verbose=False)[0]
            _=r.boxes.data.cpu().numpy();torch.cuda.synchronize()
            samples.append((time.perf_counter()-t)*1000)
        results.append({'model':n,'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'samples':len(samples),'mean_ms':float(np.mean(samples)),'median_ms':float(np.median(samples)),
            'p95_ms':float(np.percentile(samples,95)),'peak_torch_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
            'samples_ms':samples})
        del model,r;gc.collect();torch.cuda.empty_cache()
    result={'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'batch':1,'input_size':640,
        'protocol':'20 preloaded test images (10/weather), three shuffled passes, five warmups/model, explicit CUDA synchronization; includes CPU box transfer; CARLA must be stopped.',
        'limits':'Sequential model order, one computer, no simulator/control or disk IO. Reciprocal latency is not end-to-end driving FPS.',
        'results':results}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({x['model']:round(x['median_ms'],2) for x in results}))

if __name__=='__main__':main()
