"""Native-resolution experiment command line. Run from project root after install."""
import argparse
import json
from pathlib import Path
from filament_mining.experiment import prepare,run,collect

p=argparse.ArgumentParser(description=__doc__)
sub=p.add_subparsers(dest='command',required=True)
a=sub.add_parser('prepare');a.add_argument('--dataset-root',required=True);a.add_argument('--output',required=True);a.add_argument('--config',default='configs/research.json');a.add_argument('--dev-count',type=int,default=0)
a=sub.add_parser('run');a.add_argument('--dataset-root',required=True);a.add_argument('--plan',required=True);a.add_argument('--output',required=True);a.add_argument('--task-id',type=int,required=True);a.add_argument('--phase',choices=['development','evaluation'],default='development');a.add_argument('--frozen')
a=sub.add_parser('collect');a.add_argument('--plan',required=True);a.add_argument('--runs',required=True);a.add_argument('--output',required=True);a.add_argument('--phase',choices=['development','evaluation'],default='development');a.add_argument('--frozen')
args=p.parse_args()
if args.command=='prepare':prepare(args.dataset_root,args.output,json.loads(Path(args.config).read_text()),args.dev_count)
elif args.command=='run':run(args.dataset_root,args.plan,args.output,args.task_id,args.phase,args.frozen)
else:collect(args.plan,args.runs,args.output,args.phase,args.frozen)
