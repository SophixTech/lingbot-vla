"""User-requested stop only after durable DCP and completed HF export."""
import json,os,re,signal,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'output/slip_v1_b16_long'
def record(**kw):
 (P/'requested_stop.json').write_text(json.dumps(kw,indent=2))
record(state='waiting_for_checkpoint',requested_step=500)
while not (P/'exit.json').exists():
 log=(P/'train.log').read_text(errors='replace')
 if re.search(r'Distributed checkpoint saved at .*global_step_500 successfully!',log) and re.search(r'\[async_hf\] HF checkpoint finished for .*global_step_500 in ',log):
  cp=P/'checkpoints/global_step_500'
  index=cp/'hf_ckpt/model.safetensors.index.json'
  if not index.exists():raise RuntimeError('HF index missing')
  for name in set(json.loads(index.read_text())['weight_map'].values()):
   if not (index.parent/name).is_file():raise RuntimeError('HF shard missing: '+name)
  pid=json.loads((P/'process.json').read_text())['training_pid']
  cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ')
  if b'torch.distributed.run' not in cmd or b'slip_v1_b16_long' not in cmd:raise RuntimeError('Process identity mismatch')
  steps=re.findall(r'Step (\d+)/',log)
  record(state='stop_requested',requested_step=500,last_logged_step=int(steps[-1]),checkpoint_verified=True,training_pid=pid)
  os.kill(pid,signal.SIGTERM)
  while not (P/'exit.json').exists():time.sleep(2)
  record(state='stopped',requested_step=500,last_logged_step=int(steps[-1]),checkpoint_verified=True,training_pid=pid,exit=json.loads((P/'exit.json').read_text()))
  break
 time.sleep(2)
print((P/'requested_stop.json').read_text(),flush=True)
