"""Run identical frozen nonzero predictors through the two native anonymous DDIM samplers."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent


def digest(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class FixedPredictor(nn.Module):
    channels = out_dim = 1
    self_condition = random_or_learned_sinusoidal_cond = False

    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, x, t, *args, **kwargs):
        self.inputs.append({'t':int(t[0]), 'x_sha256':digest(x)})
        return .18*x.tanh()+.07*(2*x+t.float().view(-1,1,1,1)/64).sin()


def run(label):
    from target_api import load
    wrapper = load(label)
    torch.set_num_threads(2)
    samples, records = {}, {}
    for obj in ('pred_noise','pred_v'):
        for clip in (False,True):
            key = f'{obj}_minsnr_{int(clip)}'
            net = FixedPredictor()
            model = wrapper(net, image_size=8, timesteps=64, sampling_timesteps=24,
                            objective=obj, beta_schedule='cosine', loss_type='l2',
                            auto_normalize=True, min_snr_loss_weight=clip, min_snr_gamma=5.)
            # Explicit eta is unnecessary because the shared public contract defines 0 as default.
            torch.manual_seed(817)
            with torch.inference_mode(), contextlib.redirect_stderr(io.StringIO()):
                y = model.sample(batch_size=8).cpu()
            samples[key] = y.numpy()
            records[key] = {'denoiser_inputs':net.inputs,'output_sha256':digest(y),
                            'mean':y.mean().item(),'min':y.min().item(),'max':y.max().item()}
    out = HERE / f'objective_sampler_{label}'
    np.savez_compressed(out.with_suffix('.npz'), **samples)
    out.with_suffix('.json').write_text(json.dumps(records, indent=2)+'\n', encoding='utf-8')


def compare():
    by_label = {lab: json.loads((HERE/f'objective_sampler_{lab}.json').read_text()) for lab in ('A','B')}
    outputs = {lab: np.load(HERE/f'objective_sampler_{lab}.npz', allow_pickle=False) for lab in ('A','B')}
    summary = {}
    for key, a in by_label['A'].items():
        b = by_label['B'][key]
        summary[key] = {'same_first_input':a['denoiser_inputs'][0]==b['denoiser_inputs'][0],
                        'same_complete_input_trace':a['denoiser_inputs']==b['denoiser_inputs'],
                        'calls':len(a['denoiser_inputs']), 'same_output_sha256':a['output_sha256']==b['output_sha256'],
                        'max_abs_pixel_difference':float(np.abs(outputs['A'][key]-outputs['B'][key]).max()),
                        'a_sha256':a['output_sha256'], 'b_sha256':b['output_sha256']}
    for v in outputs.values(): v.close()
    result = json.dumps(summary,indent=2)+'\n'
    (HERE/'objective_sampler_comparison.json').write_text(result,encoding='utf-8')
    print(result)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['A','B','compare'])
    args = ap.parse_args()
    if args.action=='compare': compare()
    else: run(args.action)
