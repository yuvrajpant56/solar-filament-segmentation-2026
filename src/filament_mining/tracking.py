"""Optional W&B logging. Credentials are read by the SDK, never stored in config."""
import os
from pathlib import Path
import warnings


class Tracker:
    def __init__(self, output, name, group, config):
        self.run = None
        self.sdk = None
        mode = os.environ.get('WANDB_MODE', 'disabled')
        if mode not in ('disabled', 'offline', 'online'):
            raise ValueError('WANDB_MODE must be disabled, offline, or online')
        self.details = {'mode': mode}
        if mode == 'disabled':
            return
        try:
            import wandb
        except ImportError:
            raise RuntimeError("Install tracking support: pip install -e '.[tracking]'") from None
        project = os.environ.get('WANDB_PROJECT', 'solar-filament-course')
        entity = os.environ.get('WANDB_ENTITY') or None
        if mode == 'online' and not os.environ.get('WANDB_API_KEY'):
            raise RuntimeError('Set WANDB_API_KEY using the documented hidden terminal prompt')
        self.sdk = wandb
        try:
            self.run = wandb.init(project=project, entity=entity, mode=mode,
                                  name=name, group=group[:16], job_type=config['phase'],
                                  dir=str(Path(output).resolve()), config=config)
        except Exception:
            raise RuntimeError('W&B initialization failed; verify key, entity, project and connection, or use offline mode') from None
        self.details.update(run_id=self.run.id, project=project, entity=entity)
        if mode == 'online':
            self.details['url'] = self.run.url

    def log_image(self, step, filename, metrics, seconds, info, figure):
        if self.run is None:
            return
        payload = {f'image/{k}': v for k,v in metrics.items()}
        payload.update(image_number=step, filename=filename, image_seconds=seconds,
                       clusters_found=info['clusters_found'], degenerate=int(info['degenerate']),
                       fit_pixels=info['fit_pixels'], total_pixels=info['total_pixels'])
        if Path(figure).exists():
            payload['example'] = self.sdk.Image(str(figure), caption=filename)
        self.run.log(payload, step=step)

    def comparison(self, results):
        if self.run is None:
            return
        columns=['candidate','method','variant','iou','dice','precision','recall','iou_seed_std']
        rows=[[r['candidate']['id'], r['candidate']['method'], r['candidate'].get('preprocessing',{}).get('variant','combined')] +
              [r[k] for k in columns[3:]] for r in results]
        self.run.log({'comparison': self.sdk.Table(columns=columns, data=rows)})

    def finish(self, summary, paths, seconds):
        if self.run is None:
            return
        self.run.summary.update({f'mean/{k}':v for k,v in summary.items()})
        self.run.summary['runtime_seconds'] = seconds
        artifact=self.sdk.Artifact(f'outputs-{self.run.id}', type='experiment-results')
        for path in paths:
            artifact.add_file(str(path), name=Path(path).name)
        self.run.log_artifact(artifact)
        self.run.finish()

    def abort(self):
        if self.run is not None:
            try:
                self.run.finish(exit_code=1)
            except Exception:
                warnings.warn('W&B failure status could not be sent; local manifest records failure')
