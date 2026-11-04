"""Windows supervisor for long CARLA runs. Owns ONLY servers it starts.
Requires an unused RPC port 2000. Restarts between chunks and on runtime errors;
never changes scene outcomes or counts an error as a successful driving trial.
"""
import argparse,json,subprocess,sys,time,socket
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--server-exe',type=Path,required=True)
    for n in ['original','clear','rain','mixed']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--chunk-size',type=int,default=15)
    a=p.parse_args();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1',2000))==0:raise RuntimeError('Port 2000 is already used; this supervisor will not stop an existing server')
    import carla
    root=Path(__file__).resolve().parent;attempt=0;stalled=0
    while True:
        rows=json.loads((a.output/'results.json').read_text()) if (a.output/'results.json').exists() else []
        completed=sum(r['status']!='error' for r in rows)
        if completed==120:break
        attempt+=1
        info=subprocess.STARTUPINFO();info.dwFlags|=subprocess.STARTF_USESHOWWINDOW;info.wShowWindow=0
        with (a.output/f'server_attempt_{attempt}.log').open('a') as log:
            server=subprocess.Popen([str(a.server_exe.resolve()),'-quality-level=Epic','-RenderOffScreen','-nosound'],
                cwd=a.server_exe.resolve().parent,startupinfo=info,stdout=log,stderr=subprocess.STDOUT)
            print(f'Server attempt {attempt}, owned PID {server.pid}; {completed}/120 valid cases already saved',flush=True)
            try:
                for _ in range(90):
                    try:
                        c=carla.Client('127.0.0.1',2000);c.set_timeout(2);c.get_world();del c;break
                    except RuntimeError:time.sleep(1)
                else:raise RuntimeError('Owned simulator did not become ready')
                cmd=[sys.executable,str(root/'run_model_comparison.py'),'--output',str(a.output),'--resume',
                    '--limit-new-trials',str(a.chunk_size)]
                for n in ['original','clear','rain','mixed']:cmd+=['--'+n,str(getattr(a,n).resolve())]
                subprocess.run(cmd)
            except Exception as error:
                print(f'Owned server attempt failed: {error!r}; saved trials remain intact',flush=True)
            finally:
                # The PID is taken only from this Popen, never from a global process-name kill.
                subprocess.run(['taskkill','/PID',str(server.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                time.sleep(3)
        now=json.loads((a.output/'results.json').read_text()) if (a.output/'results.json').exists() else []
        newer=sum(r['status']!='error' for r in now)
        stalled=stalled+1 if newer<=completed else 0
        if stalled>=3:raise RuntimeError('Three server attempts without progress; inspect logs')
    print('All 120 driving trials saved without unresolved runtime errors.',flush=True)

if __name__=='__main__':main()
