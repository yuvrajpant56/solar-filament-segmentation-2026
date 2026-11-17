"""Run all tasks sequentially on Linux; resume completed tasks safely."""
import argparse
from filament_mining.runner import run_tasks

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--dataset-root',required=True)
p.add_argument('--plan',required=True)
p.add_argument('--output',required=True)
p.add_argument('--phase',choices=['development','evaluation'],default='development')
p.add_argument('--frozen')
a=p.parse_args()
run_tasks(a.dataset_root,a.plan,a.output,a.phase,a.frozen)
