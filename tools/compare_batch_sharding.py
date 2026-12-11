"""Sequential configuration experiments; no change to production configuration."""
import os,sys,json,subprocess,time,re,statistics,math
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/slip_v1_batch_comparison_v3';OUT.mkdir(exist_ok=True)
cases=[('b4_keep',4,False),('b8_keep',8,False),('b8_reshard',8,True)]
results=[]
for name,batch,reshard in cases:
 run=OUT/name;run.mkdir(exist_ok=True)
 cfg=yaml.safe_load((ROOT/'output/slip_v1_batch_comparison/base_config.yaml').read_text())
 cfg['train'].update(output_dir=str(run),micro_batch_size=batch,global_batch_size=batch*8,max_steps=40,save_steps=40,save_epochs=0,save_hf_weights=False,enable_full_shard=reshard,enable_resume=False)
 path=run/'config.yaml';path.write_text(yaml.safe_dump(cfg,sort_keys=False))
 env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',VLA_STEP_DIAG='1',TORCHINDUCTOR_CACHE_DIR=str(ROOT/'.venv/runtime-cache/inductor'),TRITON_CACHE_DIR=str(ROOT/'.venv/runtime-cache/triton'))
 start=time.time();peaks=[0.]*8
 with (run/'train.log').open('x') as log:
  p=subprocess.Popen([sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=8','tasks/vla/train_lingbotvla.py',str(path)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
  (OUT/'status.json').write_text(json.dumps({'case':name,'pid':p.pid,'started':start,'completed':results}))
  while p.poll() is None:
   q=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=20)
   with (run/'gpu.jsonl').open('a') as f:f.write(json.dumps({'time':time.time(),'csv':q.stdout})+'\n')
   for line in q.stdout.splitlines():
    a=line.split(',');peaks[int(a[0])]=max(peaks[int(a[0])],float(a[1]))
   time.sleep(5)
 text=(run/'train.log').read_text(errors='replace');steps=[(int(a),float(b),float(c)) for a,b,c in re.findall(r'Step (\d+)/.*?Loss ([\d.eE+-]+).*?StepTime ([\d.]+)s',text)]
 steady=[v for s,l,v in steps if 21<=s<=39]
 stages={};iterations=[]
 for f in (run/'step_diagnostics').glob('rank0-*.jsonl'):
  for line in f.read_text().splitlines():
   r=json.loads(line)
   if 21<=r['step']<=39:
    iterations.append(r['iteration_s'])
    for k,v in r['host_seconds'].items():stages.setdefault(k,[]).append(v)
 result={'case':name,'batch_per_gpu':batch,'global_batch':batch*8,'reshard':reshard,'returncode':p.returncode,'steps':len(steps),'wall_seconds':time.time()-start,'peak_gpu_mib':peaks,'oom':'out of memory' in text.lower(),'finite_logged_losses':all(math.isfinite(l) for s,l,v in steps),'steady_step_median_s':statistics.median(steady) if steady else None,'iteration_median_s':statistics.median(iterations) if iterations else None,'host_stage_medians_s':{k:statistics.median(v) for k,v in stages.items()}}
 if iterations:result['samples_per_second']=batch*8/statistics.mean(iterations)
 results.append(result);(OUT/'results.json').write_text(json.dumps(results,indent=2));print(json.dumps(result),flush=True)
(OUT/'status.json').write_text(json.dumps({'state':'complete','completed':results}))
