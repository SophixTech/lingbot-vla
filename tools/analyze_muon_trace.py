import json,collections,bisect
from pathlib import Path
root=Path('output/slip_v1_muon_profile');p=next((root/'traces').glob('*.json'));events=json.loads(p.read_text())['traceEvents']
scopes=[e for e in events if e.get('cat')=='user_annotation' and e['name'].startswith(('Muon/','AdamW/','Communication/'))];bythread=collections.defaultdict(list)
for e in scopes:bythread[(e['pid'],e['tid'])].append(e)
for a in bythread.values():a.sort(key=lambda e:e['ts'])
starts={k:[e['ts'] for e in v] for k,v in bythread.items()}
ids={}
for key, scopes_for_thread in bythread.items():
 ops=sorted((e for e in events if e.get('cat')=='cpu_op' and (e['pid'],e['tid'])==key),key=lambda e:e['ts'])
 active=[];i=0
 for e in ops:
  while i<len(scopes_for_thread) and scopes_for_thread[i]['ts']<=e['ts']:
   active.append(scopes_for_thread[i]);i+=1
  active=[x for x in active if x['ts']+x['dur']>=e['ts']]
  names=[x['name'] for x in active if x['ts']+x['dur']>=e['ts']+e.get('dur',0)-.1]
  lab=None
  if 'Muon/NewtonSchulz' in names:lab='NewtonSchulz'
  elif 'Communication/AllGather' in names or 'Muon/GatherFullGradient' in names:lab='Gather'
  elif any(x.startswith('Muon/') for x in names):lab='Muon_other'
  elif 'AdamW/TotalStep' in names:lab='AdamW'
  if lab and 'External id' in e.get('args',{}):ids[e['args']['External id']]=lab
counts=collections.Counter();dur=collections.Counter();names=collections.defaultdict(collections.Counter)
for e in events:
 if e.get('cat')=='kernel':
  lab=ids.get(e.get('args',{}).get('External id'))
  if lab:dur[lab]+=e['dur'];counts[lab]+=1;names[lab][e['name']]+=e['dur']
host=collections.defaultdict(list)
for e in scopes:host[e['name']].append(e['dur']/1000)
n=sum(e.get('cat')=='user_annotation' and e['name'].startswith('ProfilerStep#') for e in events)
result={'trace_steps':n,'host_scopes_ms_per_step':{k:sum(v)/n for k,v in host.items()},'kernel_duration_sum_ms_per_step':{k:v/1000/n for k,v in dur.items()},'kernel_calls_per_step':{k:v/n for k,v in counts.items()},'top_kernels_ms_per_step':{k:[{'name':name,'ms':v/1000/n} for name,v in vals.most_common(8)] for k,vals in names.items()},'note':'rank0 only; profiler adds overhead; summed kernel durations may overlap, not wall-time fractions'}
(root/'muon_breakdown.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
