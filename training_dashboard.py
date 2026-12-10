"""Read-only localhost dashboard for the existing v5 experiment queue."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import argparse,ctypes,json,os,threading,time

ROOT=Path(__file__).resolve().parent
STAGE=ROOT/'experiments/paper_definition_audit_20261028'
PAGE=ROOT/'training_dashboard.html'
FAMILIES=('transport','nominal','breakdown','rework')
LABELS={'transport':'模糊运输','nominal':'新工件到达','breakdown':'机器故障','rework':'工件返工'}
CACHE={};LOCK=threading.Lock()

def read_json(path,default):
    for attempt in range(3):
        try:return json.loads(path.read_text(encoding='utf8'))
        except FileNotFoundError:return default
        except (PermissionError,json.JSONDecodeError):
            if attempt==2:return default
            time.sleep(.015)

def read_rows(path):
    try:stat=path.stat()
    except FileNotFoundError:return [],None
    key=(stat.st_mtime_ns,stat.st_size)
    old=CACHE.get(str(path))
    if old and old[0]==key:return old[1],stat.st_mtime
    rows=[]
    try:
        # Ignore an incomplete append at the end; never invent a data point.
        for line in path.read_text(encoding='utf8').splitlines():
            try:rows.append(json.loads(line))
            except json.JSONDecodeError:continue
    except (FileNotFoundError,PermissionError):return (old[1] if old else []),None
    CACHE[str(path)]=(key,rows)
    return rows,stat.st_mtime

def process_alive(pid):
    if not pid:return None
    if os.name=='nt':
        k=ctypes.WinDLL('kernel32',use_last_error=True)
        k.OpenProcess.argtypes=[ctypes.c_ulong,ctypes.c_bool,ctypes.c_ulong]
        k.OpenProcess.restype=ctypes.c_void_p
        k.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_ulong]
        k.CloseHandle.argtypes=[ctypes.c_void_p]
        handle=k.OpenProcess(0x100000,False,int(pid))
        if not handle:return None if ctypes.get_last_error()==5 else False
        try:return k.WaitForSingleObject(handle,0)==258
        finally:k.CloseHandle(handle)
    try:os.kill(int(pid),0);return True
    except ProcessLookupError:return False
    except PermissionError:return None

def snapshot():
    with LOCK:
        pipeline=read_json(STAGE/'pipeline_status.json',{})
        comparison=read_json(STAGE/'comparison_status.json',{})
        workers={w['family']:w for w in pipeline.get('workers',[])}
        families=[]
        for family in FAMILIES:
            folder=STAGE/'results'/family/'seed_50'
            history,mtime=read_rows(folder/'history.jsonl')
            validation,_=read_rows(folder/'validation.jsonl')
            progress=read_json(folder/'progress.json',pipeline.get('progress',{}).get(family,{}))
            worker=workers.get(family);alive=process_alive(worker.get('pid')) if worker else None
            episode=int(history[-1]['episode']) if history else int(progress.get('episode',0))
            total=int(progress.get('total',pipeline.get('episodes_per_model',2000)))
            status=progress.get('status','queued')
            if progress.get('status')=='failed':phase='failed'
            elif worker and alive is False:phase='updating'
            elif worker and worker['mode']=='evaluate':phase='evaluating'
            elif worker and worker['mode']=='compare':phase='comparing'
            elif worker:
                phase=('validating' if episode and episode%100==0 and int(progress.get('episode',0))<episode else 'training')
            elif family in pipeline.get('completed',[]):phase='complete'
            elif status=='complete':phase='trained'
            elif pipeline.get('status')=='comparison' and family in comparison.get('families',{}):phase='comparing'
            elif pipeline.get('status')=='failed' and status!='queued':phase='stopped'
            elif status in ('training','stopped'):phase='stopped'
            else:phase='queued'
            best=min((v['mean_ttc'] for v in validation),default=None)
            latest=history[-1] if history else None
            recent=history[-20:]
            seconds_per_episode=None
            if len(history)>1:
                start=history[max(0,len(history)-21)];end=history[-1]
                seconds_per_episode=(end['seconds']-start['seconds'])/max(1,end['episode']-start['episode'])
            families.append(dict(id=family,label=LABELS[family],phase=phase,process_alive=alive,
                comparison=comparison.get('families',{}).get(family),
                episode=episode,total=total,updates=latest['updates'] if latest else 0,
                latest_ttc=latest['ttc'] if latest else None,
                recent_mean=sum(r['ttc'] for r in recent)/len(recent) if recent else None,
                best_validation=best,latest_validation=validation[-1] if validation else None,
                activity_age_seconds=max(0,time.time()-mtime) if mtime else None,
                seconds_per_episode=seconds_per_episode,
                error=progress.get('error'),
                history=[dict(episode=r['episode'],ttc=r['ttc'],updates=r['updates'],done=bool(r.get('done',False)),
                              case=r.get('problem',{}).get('case',{})) for r in history],
                validation=[dict(episode=v['episode'],ttc=v['mean_ttc']) for v in validation]))
        return dict(server_time=time.time(),pipeline_status=pipeline.get('status','unknown'),
            method_version=pipeline.get('method_version',6 if (STAGE/'source_v6').exists() else 5),comparison=comparison,
            pipeline_error=pipeline.get('error') or pipeline.get('reason'),seed=pipeline.get('seed',50),families=families,
            total_episodes=sum(f['total'] for f in families),completed_episodes=sum(f['episode'] for f in families))

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        route=self.path.split('?',1)[0]
        try:
            if route=='/api/status':
                data=json.dumps(snapshot(),ensure_ascii=False,allow_nan=False).encode('utf8');kind='application/json; charset=utf-8'
            elif route in ('/','/index.html'):
                data=PAGE.read_bytes();kind='text/html; charset=utf-8'
            elif route=='/healthz':data=b'ok';kind='text/plain'
            elif route=='/favicon.ico':self.send_response(204);self.end_headers();return
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',kind)
            self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)))
            self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):pass
        except Exception:
            self.send_error(500,'Unable to read current progress')

    def log_message(self,*args):pass

def main():
    global STAGE
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=0);p.add_argument('--stage');a=p.parse_args()
    if a.stage:STAGE=Path(a.stage).resolve()
    server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler)
    host,port=server.server_address
    info=dict(url=f'http://{host}:{port}/',pid=os.getpid(),started_at=time.time())
    dest=STAGE/'live_dashboard';dest.mkdir(exist_ok=True)
    (dest/'server.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print(json.dumps(info),flush=True)
    server.serve_forever(poll_interval=.5)

if __name__=='__main__':main()
