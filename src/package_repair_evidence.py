"""Archive complete batch evidence with checked browser-compatible video copies.

Original MP4v files remain untouched. Frame count, dimensions and frame rate
must match H.264 copies. Images/masks/labels are preserved byte for byte.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def probe(p):
    return json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,nb_frames,avg_frame_rate', '-of', 'json', str(p)],stderr=subprocess.PIPE))['streams'][0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True)
    a = p.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    assert not a.output.exists(), 'Keep previous archives unchanged'
    videos = sorted(a.batch.glob('**/drive.mp4'))
    def convert(source):
        original_sha = sha(source)
        summary_path=source.parent/'summary.json'
        summary=json.loads(summary_path.read_text()) if summary_path.exists() else None
        try:
            original_info=probe(source)
        except (subprocess.CalledProcessError,KeyError,IndexError):
            if summary is not None and summary['status']!='error':
                raise RuntimeError('A valid completed trial has an unreadable video: '+str(source))
            return source.resolve(),source,{'source_sha256':original_sha,'archive_sha256':original_sha,
                'source_bytes':source.stat().st_size,'archive_bytes':source.stat().st_size,
                'unplayable_original_retained':True,
                'derivation':'Unfinalized video from an interrupted simulator attempt. Stored byte-for-byte, not playable and not a valid driving trial; no frame/rate claim.'}
        if summary is not None and summary['status']!='error':
            assert int(original_info['nb_frames'])==summary['frames']
        target = a.cache / (original_sha + '.mp4')
        if not target.exists():
            subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', str(source),
                '-map', '0:v:0', '-c:v', 'libx264', '-threads', '2', '-preset', 'veryfast', '-crf', '23',
                '-pix_fmt', 'yuv420p', '-fps_mode', 'passthrough', '-movflags', '+faststart', '-an', str(target)], check=True)
        info = original_info
        assert info == probe(target) and str(info['nb_frames']).isdigit()
        return source.resolve(), target, {'source_sha256': original_sha, 'archive_sha256': sha(target),
            'stream': info, 'source_bytes': source.stat().st_size, 'archive_bytes': target.stat().st_size,
            'derivation': 'H.264 CRF23 browser copy; no resize/crop/frame removal/rate change; lossy codec only. Original retained locally.'}
    derived = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, (source, target, info) in enumerate(pool.map(convert, videos), 1):
            derived[source] = (target, info)
            if i % 10 == 0:
                print('Videos', i, '/', len(videos), flush=True)
    checks = {}; video_info = {}
    prefix = 'repair_runs/' + a.batch.name
    with zipfile.ZipFile(a.output, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for source in sorted(a.batch.rglob('*')):
            if not source.is_file() or source.suffix in ('.tmp',):
                continue
            name = prefix + '/' + source.relative_to(a.batch).as_posix()
            target = source
            if source.resolve() in derived:
                target, info = derived[source.resolve()]
                video_info[name] = info
            compression = zipfile.ZIP_STORED if target.suffix.lower() in ('.mp4', '.jpg', '.png') else zipfile.ZIP_DEFLATED
            z.write(target, name, compress_type=compression)
            checks[name] = sha(target)
        z.writestr('run_checksums.json', json.dumps(checks, indent=2))
        z.writestr('video_derivations.json', json.dumps(video_info, indent=2))
    # Verify central directory and CRC of every archived member, including negatives.
    with zipfile.ZipFile(a.output) as z:
        assert z.testzip() is None
    record = {'file': a.output.name, 'sha256': sha(a.output), 'bytes': a.output.stat().st_size,
        'files': len(checks), 'videos': len(videos), 'batch': a.batch.name,
        'unplayable_interrupted_attempt_videos_retained':sum(v.get('unplayable_original_retained',False) for v in video_info.values()),
        'includes': 'All attempts, negative outcomes, RGB, instance masks, labels, logs, module snapshots, blind diagnoses, frozen protocol.'}
    a.output.with_suffix('.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
