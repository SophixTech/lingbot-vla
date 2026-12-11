"""Wait for the owned baseline run to exit, then verify and benchmark in isolation."""
import json,subprocess,time,os,sys,statistics,re
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/muon_owner_validation';OUT.mkdir(exist_ok=True)
def status(**kw):(OUT/'status.json').write_text(json.dumps(kw,indent=2))
status(state='waiting_for_batch16_long')
while not (ROOT/'output/slip_v1_b16_long/exit.json').exists():time.sleep(30)
stop_file=ROOT/'output/slip_v1_b16_long/requested_stop.json'
planned_stop=json.loads(stop_file.read_text()) if stop_file.exists() else {}
if json.loads((ROOT/'output/slip_v1_b16_long/exit.json').read_text())['returncode']!=0 and not (planned_stop.get('checkpoint_verified') and planned_stop.get('state') in ('stop_requested','stopped')):
 status(state='blocked',reason='Baseline long run failed; review before benchmarking');sys.exit(1)
# Do not compete with any other GPU process started meanwhile.
while True:
 q=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True)
 if q.returncode!=0:status(state='blocked',reason='GPU visibility unavailable');sys.exit(1)
 if not q.stdout.strip():break
 status(state='waiting_for_idle_gpus');time.sleep(30)
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',OMP_NUM_THREADS='4',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',VLA_STEP_DIAG='1',TORCHINDUCTOR_CACHE_DIR=str(ROOT/'.venv/runtime-cache/inductor'),TRITON_CACHE_DIR=str(ROOT/'.venv/runtime-cache/triton'))
def run(entry,log,cfg=None,extra=None):
 e=env.copy();e.update(extra or {})
 cmd=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=8',entry]
 if cfg:cmd.append(str(cfg))
 with log.open('w') as f:return subprocess.run(cmd,cwd=ROOT,env=e,stdout=f,stderr=subprocess.STDOUT).returncode
status(state='gpu_correctness')
rc=run('experiments/muon_owner/check.py',OUT/'gpu_check.log',extra={'MUON_CHECK_CUDA':'1'})
if rc:status(state='rejected',reason='GPU bitwise check failed; candidate not promoted');sys.exit(rc)
results=[]
for name,entry in [('baseline_before','tasks/vla/train_lingbotvla.py'),('candidate','experiments/muon_owner/train.py'),('baseline_after','tasks/vla/train_lingbotvla.py')]:
 status(state='benchmarking',case=name)
 c=yaml.safe_load((ROOT/'configs/vla/slip_v1_b16_long.yaml').read_text());c['train'].update(output_dir=str(OUT/name),max_steps=40,save_steps=0,save_epochs=0,save_hf_weights=False,save_final_checkpoint=False,enable_resume=False)
 cfg=OUT/(name+'.yaml');cfg.write_text(yaml.safe_dump(c,sort_keys=False));log=OUT/(name+'.log');rc=run(entry,log,cfg)
 rows=[]
 for p in (OUT/name/'step_diagnostics').glob('rank0-*.jsonl'):
  rows.extend(json.loads(l) for l in p.read_text().splitlines())
 rows=[r for r in rows if 21<=r['step']<=39]
 if rc or len(rows)!=19:status(state='failed',case=name,returncode=rc);sys.exit(1)
 result={'case':name,'iteration_mean_s':statistics.mean(r['iteration_s'] for r in rows),'optimizer_median_s':statistics.median(r['host_seconds']['optimizer_step_host'] for r in rows)};results.append(result);(OUT/'results.json').write_text(json.dumps(results,indent=2))
base=(results[0]['iteration_mean_s']+results[2]['iteration_mean_s'])/2;speed=base/results[1]['iteration_mean_s'];drift=abs(results[0]['iteration_mean_s']-results[2]['iteration_mean_s'])/base
status(state='complete',speedup=speed,baseline_drift=drift,performance_promising=speed>max(1.05,1+2*drift),note='No automatic production promotion; full training trajectory validation still required',results=results)
