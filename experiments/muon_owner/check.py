"""Compare distributed NS and real optimizer updates, gradients and state."""
import os,sys,inspect,textwrap,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor,Shard
import lingbotvla.optim.muon as m
from owned_ns import owned_newton_schulz

use_cuda=os.environ.get('MUON_CHECK_CUDA')=='1'
if use_cuda:torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
device=torch.device('cuda',int(os.environ.get('LOCAL_RANK','0'))) if use_cuda else torch.device('cpu')
dist.init_process_group('nccl' if use_cuda else 'gloo');rank=dist.get_rank();torch.set_num_threads(1)
checks=0
for n in [1,2,3,5,8]:
 for shape in ([(8,4),(4,8),(8,8),(512,2048),(2048,512)] if use_cuda else [(8,4),(4,8),(8,8)]):
  torch.manual_seed(42+n);x=torch.randn(n,*shape,device=device)
  ref=m.batched_newton_schulz(x)
  got=owned_newton_schulz(x,m.batched_newton_schulz,m.DEFAULT_NS_COEFFICIENTS,5,m.EPS)
  torch.testing.assert_close(got,ref,rtol=0,atol=0);checks+=1
# Compare actual optimizer integration, including multiple LR groups and missing gradients.
class Candidate(m.DistributedMuon):pass
src=textwrap.dedent(inspect.getsource(m.DistributedMuon._step_megabatch_chunk))
old='stacked_ortho = batched_newton_schulz(stacked_full, ns_coefficients, ns_steps, eps)'
ns=dict(m.__dict__,owned_newton_schulz=owned_newton_schulz)
exec(src.replace(old,'stacked_ortho = owned_newton_schulz(stacked_full, batched_newton_schulz, ns_coefficients, ns_steps, eps, pg)'),ns)
Candidate._step_megabatch_chunk=ns['_step_megabatch_chunk']
mesh=init_device_mesh(device.type,(dist.get_world_size(),),mesh_dim_names=('dp',))
torch.manual_seed(123)
base=[torch.randn(16,8,device=device) for _ in range(5)]
def params():return [torch.nn.Parameter(distribute_tensor(t.clone(),mesh,[Shard(0)])) for t in base]
a,b=params(),params()
def groups(ps):return [{'params':ps[:3],'lr':5e-5},{'params':ps[3:],'lr':1.4e-4}]
oa=m.DistributedMuon(groups(a),weight_decay=.01);ob=Candidate(groups(b),weight_decay=.01)
for step in range(3):
 for i,(pa,pb) in enumerate(zip(a,b)):
  if i==2 and step==0:pa.grad=pb.grad=None;continue
  torch.manual_seed(1000+10*step+i);g=torch.randn_like(base[i]);pa.grad=distribute_tensor(g.clone(),mesh,[Shard(0)]);pb.grad=distribute_tensor(g.clone(),mesh,[Shard(0)])
 oa.step();ob.step()
 for pa,pb in zip(a,b):
  torch.testing.assert_close(pa.to_local(),pb.to_local(),rtol=0,atol=0)
  if pa in oa.state:
   for key,val in oa.state[pa].items():torch.testing.assert_close(val.to_local(),ob.state[pb][key].to_local(),rtol=0,atol=0)
 checks+=1
if rank==0:print(json.dumps({'passed':True,'checks':checks,'world_size':dist.get_world_size(),'backend':dist.get_backend(),'device':str(device),'comparison':'bitwise'}),flush=True)
dist.destroy_process_group()
