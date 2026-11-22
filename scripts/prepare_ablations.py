"""Add four ablation plans using exactly the completed study's image sets/grid."""
import argparse
import copy
import json
from pathlib import Path
from filament_mining.data import digest
from filament_mining.experiment import write_json


def build_plan(base):
    if base['id']!=digest({k:v for k,v in base.items() if k!='id'}):
        raise ValueError('Base plan has been modified')
    plan=copy.deepcopy(base)
    candidates=[]
    for variant in ['original','gaussian','clahe','blackhat']:
        for original in base['candidates']:
            c=copy.deepcopy(original);c.pop('id')
            c['preprocessing']['variant']=variant
            c['id']=digest(c)[:12];candidates.append(c)
    plan['candidates']=candidates
    plan['base_plan_id']=base['id']
    plan['experiment']='Four additional preprocessing ablations; exploratory after prior evaluation inspection'
    plan.pop('id');plan['id']=digest(plan)
    return plan


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-plan',default='splits/course_v1/plan.json')
    p.add_argument('--output',default='splits/ablations_v1')
    a=p.parse_args();out=Path(a.output)
    if 'raw' in out.resolve().parts:raise ValueError('Do not write inside raw data')
    if out.exists() and any(out.iterdir()):raise FileExistsError('Use a new directory')
    plan=build_plan(json.loads(Path(a.base_plan).read_text()))
    out.mkdir(parents=True,exist_ok=True);write_json(out/'plan.json',plan)
    for phase in ['development','evaluation']:
        (out/f'{phase}_images.txt').write_text('\n'.join(plan[phase])+'\n')
    write_json(out/'tasks.json',[dict(candidate=c['id'],seed=s) for c in plan['candidates'] for s in plan['settings']['seeds']])
    print(f"{len(plan['candidates'])} configurations; {len(plan['candidates'])*len(plan['settings']['seeds'])} tuning tasks; 36 evaluation tasks")


if __name__=='__main__':main()
