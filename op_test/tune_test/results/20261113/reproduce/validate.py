import csv,json,math,collections,sys,statistics
from pathlib import Path
import yaml
root=Path(sys.argv[1]);cfg=yaml.safe_load((root/'tune.yml').read_text());cases=yaml.safe_load((root/'masked_cases.yml').read_text())
rows=list(csv.DictReader((root/'sweep.csv').open()));expected={(e,n,k,v) for e in cases['e_list'] for n,k in cases['shapes'] for v in cases['expected']}
by=collections.defaultdict(list)
for r in rows:
 key=tuple(int(r[x]) for x in ('E','N','K','expected_m'));mode=int(r['mode']);repeat=int(r['repeat'])
 assert mode in cfg['modes'] and key in expected,(key,mode)
 assert math.isfinite(float(r['cost_us'])) and float(r['cost_us'])>0,r
 assert math.isfinite(float(r['median_cost_us'])),r
 by[key].append(r)
assert set(by)==expected,(len(by),len(expected))
assert len(rows)==len(expected)*len(cfg['modes'])*cfg['repeats'],len(rows)
cu_set={int(r['num_cus']) for r in rows};assert len(cu_set)==1
cu=next(iter(cu_set));device=json.loads((root/'device.json').read_text());assert device['arch'].split(':')[0]==cfg['arch'];assert cfg['arch']!='gfx938' or cu==device['cus'];best=[];wins=collections.Counter()
for key,rr in sorted(by.items()):
 assert {(int(r['mode']),int(r['repeat'])) for r in rr}=={(m,t) for m in cfg['modes'] for t in range(cfg['repeats'])}
 costs={m:float(next(r for r in rr if int(r['mode'])==m)['median_cost_us']) for m in cfg['modes']}
 for m in cfg['modes']:
  actual_median=statistics.median(float(r['cost_us']) for r in rr if int(r['mode'])==m)
  assert math.isclose(costs[m],actual_median,rel_tol=1e-12),(key,m,costs[m],actual_median)
  assert all(float(r['median_cost_us'])==costs[m] for r in rr if int(r['mode'])==m)
 mode=min(cfg['modes'],key=lambda m:costs[m]);wins[mode]+=1
 e,n,k,v=key;suffix=f'_CU{cu}' if cfg['arch']=='gfx938' else ''
 path=root/'configs'/cfg['arch']/'w8a8_masked'/'hipc_pair32'/f'DEEPGEMM_W8A8_INT8_MASKED_E{e}_N{n}_K{k}{suffix}.json'
 actual=json.loads(path.read_text())['configs'][str(v)]['MODE'];assert actual==mode,(path,v,actual,mode)
 record=dict(arch=cfg['arch'],num_cus=cu,E=e,N=n,K=k,expected_m=v,best_mode=mode,best_us=costs[mode])
 for m in cfg['modes']:record[f'mode{m}_us']=costs[m]
 best.append(record)
with (root/'best.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(best[0]),lineterminator="\n");w.writeheader();w.writerows(best)
summary=dict(arch=cfg['arch'],num_cus=cu,cases=len(expected),rows=len(rows),modes=cfg['modes'],repeats=cfg['repeats'],wins=dict(wins),json_files=len(list((root/'configs'/cfg['arch']/'w8a8_masked'/'hipc_pair32').glob('*.json'))))
(root/'validation.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
