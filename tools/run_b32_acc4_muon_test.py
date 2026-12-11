"""Run training with 10-second host samples and durable 10-minute summaries."""
import csv, io, json, os, re, subprocess, sys, time
from pathlib import Path
from datetime import datetime, timezone
import statistics
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'output/slip_v1_b32_acc4_muon_owner_test'
RUN.mkdir(parents=True,exist_ok=True)
def stamp(): return datetime.now(timezone.utc).isoformat()
def snapshot():
    cpu=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:]))
    disks={}
    for line in Path('/proc/diskstats').read_text().splitlines():
        a=line.split()
        if not a[2].startswith(('loop','ram')): disks[a[2]]=[int(a[i]) for i in (5,9,12)]
    mem={a.split(':')[0]:int(a.split()[1]) for a in Path('/proc/meminfo').read_text().splitlines() if a.startswith(('MemAvailable:','MemTotal:','Dirty:','Writeback:'))}
    q=subprocess.run(['nvidia-smi','--query-gpu=index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15)
    gpu=[]
    for row in csv.reader(io.StringIO(q.stdout)):
        try: gpu.append(list(map(float,row)))
        except ValueError: pass
    return {'timestamp':stamp(),'monotonic':time.monotonic(),'cpu':cpu,'disks':disks,'memory_kib':mem,'gpu':gpu,'gpu_error':q.stderr if q.returncode else None,'loadavg':os.getloadavg()}
def summary(samples,start,end):
    text=(RUN/'train.log').read_text(errors='replace')
    steps=[]
    for m in re.finditer(r'(\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}).*?Step (\d+)/.*?Loss ([\d.]+).*?StepTime\s+([\d.]+)s',text):
        ts=datetime.strptime(m[1],'%m/%d/%Y %H:%M:%S').replace(tzinfo=timezone.utc).timestamp()
        if start<=ts<=end: steps.append({'step':int(m[2]),'loss':float(m[3]),'seconds':float(m[4])})
    result={'timestamp':stamp(),'window_seconds':end-start,'samples':len(samples),'completed_steps':len(steps),'last_step':steps[-1] if steps else None,'training_samples_per_second':len(steps)*1024/(end-start),'gpu':[]}
    for i in range(8):
        rows=[g for s in samples for g in s['gpu'] if int(g[0])==i]
        if rows: result['gpu'].append({'index':i,'util_mean_pct':statistics.mean(r[1] for r in rows),'util_min_pct':min(r[1] for r in rows),'memory_peak_mib':max(r[3] for r in rows),'power_mean_w':statistics.mean(r[5] for r in rows)})
    if len(samples)>1:
        a,b=samples[0],samples[-1]; dt=b['monotonic']-a['monotonic']; delta=[y-x for x,y in zip(a['cpu'],b['cpu'])]; total=sum(delta[:8])
        result['cpu_busy_pct']=100*(total-delta[3]-delta[4])/max(total,1); result['cpu_iowait_pct']=100*delta[4]/max(total,1)
        result['disk_rates']={k:{'read_mib_s':(v[0]-a['disks'][k][0])*512/dt/2**20,'write_mib_s':(v[1]-a['disks'][k][1])*512/dt/2**20,'busy_pct':(v[2]-a['disks'][k][2])/dt/10} for k,v in b['disks'].items() if k in a['disks']}
        result['memory_available_gib']=b['memory_kib']['MemAvailable']/2**20
    if steps: result['step_time_median_s']=statistics.median(s['seconds'] for s in steps)
    with (RUN/'summaries_10min.jsonl').open('a') as f: f.write(json.dumps(result)+'\n')
    (RUN/'latest_summary.json').write_text(json.dumps(result,indent=2))
def main():
    env=os.environ.copy(); env.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',VLA_STEP_DIAG='1',CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',TORCHINDUCTOR_CACHE_DIR=str(ROOT/'.venv/runtime-cache/inductor'),TRITON_CACHE_DIR=str(ROOT/'.venv/runtime-cache/triton'))
    with (RUN/'train.log').open('x') as log:
        p=subprocess.Popen([str(ROOT/'.venv/bin/python'),'-m','torch.distributed.run','--standalone','--nproc-per-node=8','experiments/muon_owner/train.py','configs/vla/slip_v1_b32_acc4_muon_owner_test.yaml'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        (RUN/'process.json').write_text(json.dumps({'supervisor_pid':os.getpid(),'training_pid':p.pid,'started':stamp(),'max_steps':40,'sample_interval_seconds':10,'summary_interval_seconds':600}))
        window=time.time(); samples=[]
        while True:
            try:
                s=snapshot(); samples.append(s)
                with (RUN/'samples_10sec.jsonl').open('a') as f:f.write(json.dumps(s)+'\n')
            except Exception as e:
                with (RUN/'monitor_errors.log').open('a') as f:f.write(stamp()+' '+repr(e)+'\n')
            now=time.time(); done=p.poll() is not None
            if now-window>=600 or done:
                summary(samples,window,now); samples=[]; window=now
            if done:
                (RUN/'exit.json').write_text(json.dumps({'returncode':p.returncode,'ended':stamp()})); break
            time.sleep(10)
if __name__=='__main__':main()
