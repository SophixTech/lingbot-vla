"""Create deterministic episode holdout and train-only chunk-relative mean/std."""
from pathlib import Path
import json, random
import numpy as np
import pyarrow.parquet as pq
import yaml
root=Path('/data/datasets/zhiyuan-data/slip-V1-1124-1130')
out=Path('output/slip_v1_prepare'); out.mkdir(parents=True,exist_ok=True)
roots=sorted(p.parent.parent for p in root.rglob('meta/info.json'))
manifest={'seed':42,'datasets':{}}
all_episodes=[]
for r in roots:
    ids=[]
    for p in sorted((r/'meta/episodes').rglob('*.parquet')):
        ids.extend(pq.read_table(p,columns=['episode_index']).column(0).to_pylist())
    assert len(ids)==len(set(ids))
    all_episodes.extend((str(r),int(i)) for i in ids)
rng=random.Random(42); test=set(rng.sample(all_episodes,round(len(all_episodes)*.05)))
for r in roots:
    ids=[i for path,i in all_episodes if path==str(r)]
    manifest['datasets'][str(r)]={'train':[i for i in ids if (str(r),i) not in test],'test':[i for i in ids if (str(r),i) in test]}
(out/'split.json').write_text(json.dumps(manifest,indent=2))
acc={}
def update(key,x):
    x=x.astype(np.float64); n,s,ss=acc.get(key,(0,0,0)); acc[key]=(n+len(x),s+x.sum(0),ss+(x*x).sum(0))
for r in roots:
    tables=[pq.read_table(p,columns=['episode_index','frame_index','observation.state','action']) for p in sorted((r/'data').rglob('*.parquet'))]
    import pyarrow as pa
    d=pa.concat_tables(tables).to_pydict(); ep=np.asarray(d['episode_index']); frame=np.asarray(d['frame_index']); state=np.asarray(d['observation.state']); action=np.asarray(d['action'])
    for eid in manifest['datasets'][str(r)]['train']:
        idx=np.where(ep==eid)[0]; idx=idx[np.argsort(frame[idx])]; s=state[idx]; a=action[idx]
        assert np.isfinite(s).all() and np.isfinite(a).all()
        update('observation.state.arm.position',s[:,:14]); update('observation.state.effector.position',s[:,14:])
        for offset in range(50):
            future=a[np.minimum(np.arange(len(a))+offset,len(a)-1)]
            update('action.arm.position',future[:,:14]-s[:,:14]); update('action.effector.position',future[:,14:])
    print('Stats:',r,flush=True)
stats={k:{'mean':(s/n).tolist(),'std':np.sqrt(np.maximum(ss/n-(s/n)**2,0)).tolist()} for k,(n,s,ss) in acc.items()}
(out/'norm_stats.json').write_text(json.dumps({'norm_stats':stats,'count':acc['observation.state.arm.position'][0]},indent=2))
c=yaml.safe_load(Path('configs/vla/package_a2d_v2_posttrain.yaml').read_text())
def paths(v):
    if isinstance(v,dict): return {k:paths(x) for k,x in v.items()}
    if isinstance(v,list): return [paths(x) for x in v]
    if isinstance(v,str) and '/lemon/model/' in v: return '/data/MODEL/'+v.split('/lemon/model/')[1]
    return v
c=paths(c); c['data'].update(train_path=str(roots[0]),train_paths=list(map(str,roots)),episode_split_manifest=str((out/'split.json').resolve()),norm_stats_file=str((out/'norm_stats.json').resolve()),num_workers=4)
c['train'].update(output_dir='output/slip_v1_smoke',micro_batch_size=2,global_batch_size=16,gradient_accumulation_steps=1,max_steps=10,save_steps=10,enable_resume=False)
Path('configs/vla/slip_v1_smoke.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
print('Episodes:',len(all_episodes)-len(test),'train,',len(test),'test',flush=True)
