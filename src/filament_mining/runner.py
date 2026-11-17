"""Sequential Linux execution with safe task-level resume and no scheduler."""
import json
import os
import subprocess
import sys
from pathlib import Path
from .data import digest
from .experiment import tasks_for


def completed_task(output, plan, phase, task_id, config, seed, frozen):
    """Only skip complete results from the same immutable plan and source code."""
    output=Path(output)
    if not output.exists() or not any(output.iterdir()):
        return False
    path=output/'manifest.json'
    if not path.exists():
        raise RuntimeError(f'Nonempty task directory without manifest: {output}')
    manifest=json.loads(path.read_text())
    source=digest({p.name:p.read_text() for p in Path(__file__).parent.glob('*.py')})
    expected=dict(plan_id=plan['id'], phase=phase, task_id=task_id, config=config,
                  seed=seed, source_hash=source, frozen_hash=digest(frozen) if frozen else None)
    if any(manifest.get(k)!=v for k,v in expected.items()):
        raise RuntimeError(f'Task belongs to a different plan/source/configuration: {output}')
    if manifest.get('status')!='complete':
        raise RuntimeError(f'Incomplete task: {output}. Check its log, move that task folder outside the runs directory, then rerun.')
    if not (output/'metrics.csv').exists() or not (output/'summary.json').exists():
        raise RuntimeError(f'Complete task is missing output files: {output}')
    requested=os.environ.get('WANDB_MODE','disabled')
    recorded=manifest.get('tracking',{}).get('mode','disabled')
    if requested!='disabled' and recorded=='disabled':
        raise RuntimeError('Completed results have no W&B logs; keep tracking mode fixed for a study')
    return True


def run_tasks(root, plan_path, output, phase='development', frozen_path=None):
    plan_path=Path(plan_path)
    plan=json.loads(plan_path.read_text())
    if digest({k:v for k,v in plan.items() if k!='id'})!=plan['id']:
        raise ValueError('Plan was modified')
    frozen=json.loads(Path(frozen_path).read_text()) if frozen_path else None
    if phase=='evaluation' and (not frozen or frozen['plan_id']!=plan['id']):
        raise ValueError('Evaluation needs a matching frozen configuration')
    if phase=='development' and frozen:
        raise ValueError('Do not pass --frozen for development')
    output=Path(output).resolve()
    dataset=Path(root).resolve()
    raw=next((p for p in [dataset,*dataset.parents] if p.name=='raw'), dataset)
    if output.is_relative_to(raw) or raw.is_relative_to(output):
        raise ValueError('Task output overlaps raw dataset')
    output.mkdir(parents=True,exist_ok=True)
    # A lock prevents two copies of this runner launching the same tasks.
    import fcntl
    with (output/'.runner.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another runner is active in this output directory') from None
        env=os.environ.copy()
        env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
        tasks=tasks_for(plan,frozen)
        entry=Path(__file__).resolve().parents[2]/'scripts/experiment.py'
        for task_id,(config,seed) in enumerate(tasks):
            target=output/f'task_{task_id:03d}'
            if completed_task(target,plan,phase,task_id,config,seed,frozen):
                print(f'Skip complete task {task_id+1}/{len(tasks)}',flush=True)
                continue
            log=output/f'task_{task_id:03d}.log'
            print(f'Running {phase} task {task_id+1}/{len(tasks)}; log: {log}',flush=True)
            command=[sys.executable,str(entry),'run','--dataset-root',str(root),'--plan',str(plan_path),
                     '--output',str(target),'--task-id',str(task_id),'--phase',phase]
            if frozen_path:command+=['--frozen',str(frozen_path)]
            with log.open('w') as stream:
                result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,env=env)
            if result.returncode:
                raise RuntimeError(f'Task {task_id} failed (exit {result.returncode}); see {log}. Later tasks were not started.')
        print(f'All {len(tasks)} {phase} tasks complete.',flush=True)
