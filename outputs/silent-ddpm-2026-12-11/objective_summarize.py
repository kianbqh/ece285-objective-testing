"""Describe the anonymous L2 probe measurements without reading specimen code."""
import json
import math
from pathlib import Path


def main():
    directory = Path(__file__).resolve().parent
    runs = {label: json.loads((directory / f"objective_{label}_l2.json").read_text())
            for label in ("A", "B")}
    rows_by_label = {label: run['rows'] for label, run in runs.items()}
    times = [0, 8, 20, 40, 65, 90]
    report = ["# Blind controlled loss measurements", "", f"Timesteps: {times}", "",
              "Each weight is loss at (formula target + 0.2) divided by 0.2². A uniform",
              "residual isolates timestep weights. Independent nonuniform residuals test",
              "the gradient with respect to every predicted pixel. The second fixture",
              "repeats each measurement with fresh noise and clean images.", ""]
    if any('observed_weight' not in r for rows in rows_by_label.values() for r in rows):
        raise ValueError("Incomplete observations. Check anonymized error classes in raw results.")
    for objective in ('pred_noise', 'pred_x0', 'pred_v'):
        for clipped in (False, True):
            report.extend([f"## {objective}, Min-SNR {('off', 'on')[clipped]}", "",
                           "| Weight | " + ' | '.join(map(str,times)) + ' |', '|---|'+'---:|'*len(times)])
            probes = {label: [r for r in rows if r['objective']==objective and r['min_snr']==clipped]
                      for label, rows in rows_by_label.items()}
            def weights(label, key):
                subset = {r['t']: r[key] for r in probes[label] if r['seed']==71}
                return [subset[t] for t in times]
            wa,wb = weights('A','observed_weight'),weights('B','observed_weight')
            ratios = [a/b for a,b in zip(wa,wb)]
            for label, values in [('A',wa),('B',wb),('A / B',ratios),('Math reference',weights('A','reference_weight'))]:
                report.append('| '+label+' | '+' | '.join(f'{v:.7g}' for v in values)+' |')
            report.extend(['', f"Spread of log(A/B) across time: {max(map(math.log,ratios))-min(map(math.log,ratios)):.6g}.", '',
                           '| Label | Matched weights | Matched spatial losses | Matched gradients | Max input error | Max loss at target | Max target shift |',
                           '|---|---:|---:|---:|---:|---:|---:|'])
            for label, rows in probes.items():
                vals = [sum(r[k] for r in rows) for k in ('weight_pass','spatial_loss_pass','gradient_match')]
                maxima = [max(abs(r[k]) for r in rows) for k in ('reference_xt_max_error','loss_at_target','uniform_target_shift')]
                report.append(f'| {label} | '+' | '.join(f'{v}/{len(rows)}' for v in vals)+' | '+' | '.join(f'{v:.5g}' for v in maxima)+' |')
            report.append('')
    (directory/'objective_measurements.md').write_text('\n'.join(report)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
