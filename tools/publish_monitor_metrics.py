"""Upload aggregate metrics to the owner-private dashboard; credential via stdin only."""
import sys,json,re,time,statistics,urllib.request
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path('/Sophix/Project/lingbot-vla-v2/output')
RUNS=[('slip_v1_b20_acc4_muon_owner_test','实验 · 每卡 20 × 累积 4 · 新版 Muon（未通过逐位一致性）',640,40,True,0),('slip_v1_b32_acc4_muon_owner_test','实验 · 每卡 32 × 累积 4 · 新版 Muon（未通过逐位一致性）',1024,40,True,0),('slip_v1_b16_long','当前 · batch 16 重新分片 · 1000 步',128,1000,True,500),('slip_v1_b8_reshard_validation','当前 · batch 8 重新分片 · 200 步',64,200,True,200),('slip_v1_long_monitor','历史 · batch 4 · 1000 步',32,1000,False,500)]
def read(p,default=None):
 try:return json.loads(p.read_text())
 except (FileNotFoundError,json.JSONDecodeError):return default

def payload():
 runs=[]
 for name,title,batch,limit,reshard,save in RUNS:
  p=ROOT/name
  if not (p/'train.log').exists():continue
  text=(p/'train.log').read_text(errors='replace');steps=[]
  for a,b,c in re.findall(r'Step (\d+)/.*?Loss ([\d.eE+-]+).*?StepTime\s+([\d.]+)s',text):steps.append({'step':int(a),'loss':float(b),'seconds':float(c)})
  raw=[]
  for line in (p/'samples_10sec.jsonl').read_text().splitlines():
   try:raw.append(json.loads(line))
   except json.JSONDecodeError:pass
  samples=[];prev=None
  for r in raw:
   gpu=r['gpu'];s={'time':datetime.fromisoformat(r['timestamp']).timestamp(),'gpu':gpu,'util':statistics.mean(g[1] for g in gpu) if gpu else 0,'mem':r['memory_kib']['MemAvailable']/2**20}
   if prev:
    dt=r['monotonic']-prev['monotonic'];d=[b-a for a,b in zip(prev['cpu'],r['cpu'])];total=sum(d[:8]);s.update(cpu=100*(total-d[3]-d[4])/max(1,total),iowait=100*d[4]/max(1,total))
    s['read']=sum((r['disks'][k][0]-prev['disks'][k][0])*512/dt/2**20 for k in ['sda','rbd0'] if k in r['disks'] and k in prev['disks']);s['write']=sum((r['disks'][k][1]-prev['disks'][k][1])*512/dt/2**20 for k in ['sda','rbd0'] if k in r['disks'] and k in prev['disks'])
   prev=r;samples.append(s)
  stages={}
  for f in (p/'step_diagnostics').glob('rank0-*.jsonl'):
   rows=[]
   for line in f.read_text().splitlines():
    try:r=json.loads(line)
    except json.JSONDecodeError:continue
    if r['step']>20 and (not save or r['step']%save):rows.append(r)
   for r in rows[-50:]:
    for k,v in r['host_seconds'].items():stages.setdefault(k,[]).append(v)
  exit=read(p/'exit.json');state=('completed' if exit['returncode']==0 else 'failed') if exit else ('saving' if steps and steps[-1]['step']>=limit else 'running')
  stop=read(p/'requested_stop.json',{})
  if stop:
   limit=stop['requested_step'];title='batch 16 · 500 步检查点后停止'
   if exit and stop.get('checkpoint_verified') and stop.get('state') in ('stop_requested','stopped'):
    state='completed';title='batch 16 · 已按要求停止 · 保留第 500 步检查点'
  logs=[l for l in text.splitlines() if ' - INFO - __main__ - Step ' in l][-6:]
  runs.append(dict(id=name,title=title,batch=batch,max_steps=limit,reshard=reshard,save_steps=save,steps=steps,samples=samples[-500:],stages={k:statistics.median(v) for k,v in stages.items()},state=state,logs=logs))
 return {'updated':time.time(),'runs':runs,'comparison':read(ROOT/'slip_v1_batch_comparison_v3/results.json',[])}
if __name__=='__main__':
 if '--check' in sys.argv:
  d=payload();print(json.dumps({'runs':len(d['runs']),'bytes':len(json.dumps(d))}));sys.exit()
 credential=json.loads(sys.stdin.readline());opener=urllib.request.build_opener(urllib.request.ProxyHandler({"https":"http://127.0.0.1:7890"}));url=credential['url']
 while True:
  try:
   req=urllib.request.Request(url,data=json.dumps(payload()).encode(),headers={'Content-Type':'application/json','OAI-Sites-Authorization':'Bearer '+credential['token']},method='POST')
   with opener.open(req,timeout=30) as r:assert r.status==200
   print(datetime.now(timezone.utc).isoformat(),'synced',flush=True)
  except Exception as e:print(datetime.now(timezone.utc).isoformat(),type(e).__name__,str(e),flush=True)
  time.sleep(10)
