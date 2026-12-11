"""Tail host samples and training log into TensorBoard without touching training."""
import json, re, time
from pathlib import Path
from datetime import datetime, timezone
from torch.utils.tensorboard import SummaryWriter
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'output/slip_v1_b32_acc4_muon_owner_test'
w=SummaryWriter(str(RUN/'runs/performance'),flush_secs=10)
w.add_text('notes/units','Host charts use elapsed seconds as Step; speed charts use optimizer step. Disk rates are host-wide physical/block-device counters (do not add parent and partition rates). GPU utilization is sampled, not kernel profiling. Cached reads are absent from disk counters. Throughput uses global batch 1024. No test-set evaluation is included.')
prev=None; origin=None; offsets={}; last_step=0
pattern=re.compile(r'(\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}).*?Step (\d+)/.*?StepTime\s+([\d.]+)s, Depth_Forward_Time\s+([\d.]+)s')
def lines(path):
    if not path.exists():return []
    with path.open() as f:
        f.seek(offsets.get(str(path),0)); data=f.read(); end=data.rfind('\n')
        if end<0:return []
        offsets[str(path)]=f.tell()-len(data[end+1:]);return data[:end].splitlines()
def scalar(tag,val,step,ts):w.add_scalar(tag,val,step,walltime=ts)
while True:
    for line in lines(RUN/'samples_10sec.jsonl'):
        r=json.loads(line); ts=datetime.fromisoformat(r['timestamp']).timestamp()
        if origin is None:origin=ts
        step=int(ts-origin)
        for g in r['gpu']:
            i=int(g[0])
            for name,val in [('util_pct',g[1]),('memory_controller_util_pct',g[2]),('allocated_gib',g[3]/1024),('free_gib',(g[4]-g[3])/1024),('power_w',g[5])]:scalar(f'gpu_{i}/{name}',val,step,ts)
        if r['gpu']:
            scalar('gpu_all/util_mean_pct',sum(g[1] for g in r['gpu'])/len(r['gpu']),step,ts)
            scalar('gpu_all/util_spread_pct',max(g[1] for g in r['gpu'])-min(g[1] for g in r['gpu']),step,ts)
            scalar('gpu_all/power_total_w',sum(g[5] for g in r['gpu']),step,ts)
        for k,v in r['memory_kib'].items():scalar('host_memory/'+k+'_gib',v/2**20,step,ts)
        for name,v in zip(['1min','5min','15min'],r['loadavg']):scalar('host_load/'+name,v,step,ts)
        if prev:
            dt=r['monotonic']-prev['monotonic']; d=[b-a for a,b in zip(prev['cpu'],r['cpu'])];total=sum(d[:8])
            for name,v in [('busy_pct',100*(total-d[3]-d[4])/max(total,1)),('iowait_pct',100*d[4]/max(total,1))]:scalar('host_cpu/'+name,v,step,ts)
            for disk,v in r['disks'].items():
                if disk not in prev['disks']:continue
                old=prev['disks'][disk]
                for name,val in [('read_mib_s',(v[0]-old[0])*512/dt/2**20),('write_mib_s',(v[1]-old[1])*512/dt/2**20),('busy_pct',(v[2]-old[2])/dt/10)]:scalar('disk_'+disk+'/'+name,val,step,ts)
        prev=r
    for line in lines(RUN/'train.log'):
        m=pattern.search(line)
        if m:
            ts=datetime.strptime(m[1],'%m/%d/%Y %H:%M:%S').replace(tzinfo=timezone.utc).timestamp();step=int(m[2]);seconds=float(m[3]);depth=float(m[4])
            for name,v in [('step_seconds',seconds),('samples_per_second',1024/seconds),('depth_forward_seconds',depth),('depth_fraction_pct',100*depth/seconds),('progress_pct',step/10)]:scalar('speed/'+name,v,step,ts)
            last_step=step
    w.flush()
    (RUN/'tensorboard_bridge_status.json').write_text(json.dumps({'updated':datetime.now(timezone.utc).isoformat(),'last_training_step':last_step,'last_host_sample':prev['timestamp'] if prev else None}))
    if (RUN/'exit.json').exists():break
    time.sleep(10)
w.close()
