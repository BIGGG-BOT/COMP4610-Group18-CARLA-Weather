"""Portable asset bootstrap. Download only the pinned upstream checkpoint.
Extract the group's release archive at repository root before using --dataset.
"""
import argparse
import hashlib
from pathlib import Path
import urllib.request
import yaml

UPSTREAM='https://huggingface.co/jkdxbns/autonomous-driving-carla/resolve/7a103e327c539dd8c67c1ec8e4aac4eb4be9c9a5/yolo_carla_best.pt'
SHA='308f1508b149b63e3b48adfabd36fc60a6b9ad30df4c5fdc21135f1188552f96'

def main():
    p=argparse.ArgumentParser();p.add_argument('--download-original',action='store_true')
    p.add_argument('--dataset',type=Path);a=p.parse_args()
    root=Path(__file__).resolve().parent
    if a.download_original:
        target=root/'models/yolo_carla_best.pt';target.parent.mkdir(exist_ok=True)
        if not target.exists():
            tmp=target.with_suffix('.download');urllib.request.urlretrieve(UPSTREAM,tmp)
            if hashlib.sha256(tmp.read_bytes()).hexdigest()!=SHA:raise RuntimeError('Upstream checkpoint hash mismatch')
            tmp.replace(target)
        if hashlib.sha256(target.read_bytes()).hexdigest()!=SHA:raise RuntimeError('Existing checkpoint hash mismatch')
        print('Original checkpoint verified:',target)
    if a.dataset:
        data=a.dataset.resolve()
        if not (data/'manifest.json').exists():raise FileNotFoundError('Extract dataset archive before preparing paths')
        for w in ('clear','rain'):
            spec={'path':(data/w).as_posix(),'train':'images/train','val':'images/val','test':'images/test',
                'names':{0:'vehicle',1:'pedestrian'}}
            (data/f'{w}.yaml').write_text(yaml.safe_dump(spec),encoding='utf-8')
        print('Local dataset paths prepared:',data)

if __name__=='__main__':main()
