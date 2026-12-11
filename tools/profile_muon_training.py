"""Profile-only entry: annotate existing optimizer functions without changing math."""
import sys,runpy,functools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import lingbotvla.optim.muon as muon

def wrap(obj,name,label):
 original=getattr(obj,name)
 @functools.wraps(original)
 def measured(*args,**kwargs):
  with torch.profiler.record_function(label):return original(*args,**kwargs)
 setattr(obj,name,measured)
wrap(muon,'batched_newton_schulz','Muon/NewtonSchulz')
wrap(muon,'_full_grad','Muon/GatherFullGradient')
wrap(muon.DistributedMuon,'step','Muon/TotalStep')
wrap(muon.DistributedMuon,'_step_megabatch_chunk','Muon/MegabatchMomentumGatherNSUpdate')
wrap(torch.distributed,'all_gather','Communication/AllGather')
wrap(torch.optim.AdamW,'step','AdamW/TotalStep')
sys.argv[0]='tasks/vla/train_lingbotvla.py'
runpy.run_path(sys.argv[0],run_name='__main__')
