"""Opt-in entrypoint; only this process uses the candidate method."""
import sys,inspect,textwrap,runpy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lingbotvla.optim.muon as muon
from owned_ns import owned_newton_schulz
source=textwrap.dedent(inspect.getsource(muon.DistributedMuon._step_megabatch_chunk))
old='stacked_ortho = batched_newton_schulz(stacked_full, ns_coefficients, ns_steps, eps)'
new='stacked_ortho = owned_newton_schulz(stacked_full, batched_newton_schulz, ns_coefficients, ns_steps, eps, pg)'
assert source.count(old)==1,'Optimizer changed; re-review candidate integration'
namespace=dict(muon.__dict__,owned_newton_schulz=owned_newton_schulz)
exec(compile(source.replace(old,new),__file__,'exec'),namespace)
muon.DistributedMuon._step_megabatch_chunk=namespace['_step_megabatch_chunk']
print('Experimental Muon: whole-matrix owner assignment; original 5-step NS and parameter groups preserved',flush=True)
sys.argv[0]='tasks/vla/train_lingbotvla.py';runpy.run_path(sys.argv[0],run_name='__main__')
