"""Generate final-report tables from the standard-check evaluation snapshots.

Run from any directory: python report/generate_tables.py
Only the Python standard library is required. Missing evidence is an error.
"""
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
DATA = HERE / 'evidence' / 'standard_checks'
TABLES = HERE / 'tables'
LABELS = {'none': 'None', 'end': 'At end', 'every5': 'Every 5 + end',
          'every1': 'Every image'}


def load(name):
    return json.loads((DATA / name).read_text())


def select(rows, **keys):
    return [r for r in rows if all(r.get(k) == v for k, v in keys.items())]


def med(rows, key, scale=1):
    values = [r[key] for r in rows if 'error' not in r and r.get(key) is not None]
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError(f'Missing/non-finite {key}: {rows[:1]}')
    return median(values) * scale


def repeated(rows, count, **keys):
    out = select(rows, **keys)
    if sorted(r['run'] for r in out) != list(range(count)):
        raise ValueError(f'Expected runs 0..{count-1}: {keys}')
    return out


def table(name, columns, header, rows, caption, label, small=True):
    text = r'\begin{table}[htbp]' + '\n' + r'\centering' + ('\\small' if small else '') + '\n'
    text += r'\setlength{\tabcolsep}{4pt}' + '\n'
    text += '\\begin{tabular}{' + columns + '}\n\\toprule\n'
    text += header + r' \\' + '\n\\midrule\n'
    for row in rows:
        text += ' & '.join(row) + r' \\' + '\n'
    text += '\\bottomrule\n\\end{tabular}\n'
    text += '\\caption{' + caption + '}\n\\label{' + label + '}\n\\end{table}\n'
    (TABLES / f'{name}.tex').write_text(text)


def main():
    TABLES.mkdir(exist_ok=True)
    ba = load('courtyard_ba_ablation.json')
    poor = load('courtyard_seed_0_24_ba_ablation.json')
    top = load('courtyard_top10_seeds_ba_none_end_every1.json')
    extra = load('courtyard_seed_groups_seeds_ba_none_end_every1.json')
    survey = load('courtyard_seed_survey.json')
    calibration = load('courtyard_intrinsics_experiment.json')
    timing = load('idle_runtime.json')
    values = {}
    for key, schedule in [('BasePosition', 'none'), ('EndPosition', 'end'), ('EveryPosition', 'every1')]:
        values[key] = f"{med(repeated(ba, 5, schedule=schedule), 'position_median_cm'):.2f}"
    for key, schedule in [('PoorBasePosition', 'none'), ('PoorEndPosition', 'end'), ('PoorEveryPosition', 'every1')]:
        values[key] = f"{med(repeated(poor, 5, schedule=schedule), 'position_median_cm'):.2f}"
    values['FocalDifference'] = f"{calibration['intrinsics']['focal_error_percent']:.2f}"
    values['PrincipalDifference'] = f"{calibration['intrinsics']['principal_point_offset_px']:.1f}"
    values['MainBasePosition']=values['BasePosition']
    values['MainEndPosition']=values['EndPosition']
    values['CalibrationSuppliedEndPosition']=f"{med(repeated(calibration['runs'],5,intrinsics='gt',schedule='end'),'position_median',100):.2f}"

    seeds = [next(r for r in survey if r['pair'] == p) for p in [[26, 27], [0, 24]]]
    geometry = []
    for label, key, fmt in [('Retained points', 'n_points', ',.0f'),
                            (r'Median triangulation angle ($^\circ$)', 'median_angle_deg', '.1f'),
                            (r'Relative rotation error ($^\circ$)', 'rotation_error_deg', '.3f'),
                            (r'Translation-direction error ($^\circ$)', 'translation_error_deg', '.3f'),
                            ('Median reprojection error (px)', 'reprojection_median_px', '.3f')]:
        geometry.append([label] + [format(r[key], fmt) for r in seeds])
    table('seed_geometry', 'lrr', r'Metric & Selected $(26,27)$ & Narrow $(0,24)$', geometry,
          'Two-view geometry before incremental reconstruction and BA; one initialisation per pair. The narrow pair uses relaxed parallax thresholds.', 'tab:seed_geometry')

    mainrows = []
    for schedule in ['none', 'end']:
        runs = repeated(ba, 5, schedule=schedule)
        mainrows.append([f"Ours, {LABELS[schedule].lower() if schedule == 'end' else 'no BA'}",f"{med(runs,'n_points'):,.0f}"] +
                        [f'{med(runs,k,s):.{n}f}' for k,s,n in
                         [('position_median_cm',1,2),('position_max_cm',1,2),
                          ('rotation_median_deg',1,3),('scan_median_cm',1,2),('within_5cm',100,1)]])
    for method, label in [('colmap_gtK',r'COLMAP, supplied $K$'),('colmap_selfcalib','COLMAP, self-calibrated')]:
        runs = select(calibration['colmap'], method=method)
        mainrows.append([label,f"{med(runs,'n_points'):,.0f}"] + [f'{med(runs,k,s):.{n}f}' for k,s,n in
                        [('position_median',100,2),('position_max',100,2),
                         ('rotation_median_deg',1,3),('scan_median',100,2),('accuracy_5cm',100,1)]])
    table('main', 'lrrrrrr', r'Method & Points & Pos. med & Pos. max & Rot. med & Scan med & Acc. 5 cm', mainrows,
          r'Courtyard camera errors (position in cm, rotation in degrees), median point-to-scan distance (cm), and point accuracy (\%). All methods register 38 views. Ours: five-run medians from the schedule study; COLMAP: one run per setting. Our variants use supplied intrinsics.', 'tab:main')

    table('runtime', 'lrrr', r'Schedule & No BA & At end & Every image',
          [['Runtime (s)'] + [f"{timing['runtime_s'][s]:.1f}" for s in ['none','end','every1']]],
          'Separate single-process timings of the incremental stage; one measurement per schedule. These measurements use the earlier 2,194-point seed for the same pair.', 'tab:runtime')

    # Disjoint groups specified before examining reconstruction errors.
    good = [tuple(r['pair']) for r in survey if r['passed']][:10]
    groups = [
        ('Passing', good),
        # The seed stage checks the point count first and stops there, so the angle of these
        # pairs is never evaluated: one group, not "too few points" and "both fail".
        ('Fails point count', [(15,16),(0,23),(36,37),(12,14),(25,35),(21,22)]),
        ('Small angle', [(28,29),(0,24),(16,17),(18,19),(14,16)]),
    ]
    combined = { (tuple(r['pair']),r['schedule'],r['run']):r for r in top+extra }
    group_rows = []
    group_summary = {}
    for label,pairs in groups:
        cells = [f'{label} ({len(pairs)})']
        group_summary[label] = {}
        for schedule in ['none','end','every1']:
            perseed = []
            for pair in pairs:
                runs = [combined[(pair,schedule,i)] for i in range(3)]
                reg = [r['n_registered'] for r in runs if r.get('n_registered') is not None]
                valid = [r for r in runs if r.get('position_median_cm') is not None and 'error' not in r]
                if valid:
                    perseed.append({'reg':median(reg), 'pos':med(valid,'position_median_cm')})
            n = len(perseed)
            group_summary[label][schedule] = {'valid_seeds':n,'total_seeds':len(pairs),
                'reg':median([r['reg'] for r in perseed]) if n else None,
                'pos':median([r['pos'] for r in perseed]) if n else None}
            if n:
                r = group_summary[label][schedule]
                cells += [f"{r['reg']:.0f}/38",f"{r['pos']:.2f}",f'{n}/{len(pairs)}']
            else:
                cells += ['No growth','n/a',f'0/{len(pairs)}']
        group_rows.append(cells)
    table('seed_groups', 'lrrrrrrrrr',
          r'& \multicolumn{3}{c}{No BA} & \multicolumn{3}{c}{At end} & \multicolumn{3}{c}{Every image} \\'+ '\n' +
          r'Group (seeds) & Reg. & Pos. & Valid & Reg. & Pos. & Valid & Reg. & Pos. & Valid',
          group_rows,
          'Seed-group medians: registered images and median camera-position error (cm), first over alignable runs per seed and then across valid seeds. Valid counts give seeds with at least one alignable run. Both registration and error summaries are conditional on these seeds; failed seeds stay in the denominator. Each seed has three runs per schedule.', 'tab:seed_groups')
    rescued = group_summary['Fails point count']['every1']
    point_end=group_summary['Fails point count']['end']
    angle = group_summary['Small angle']['every1']
    passing=group_summary['Passing']
    partial_end=med([r for r in extra if r['pair']==[0,23] and r['schedule']=='end'],'n_registered')
    partial_every=med([r for r in extra if r['pair']==[0,23] and r['schedule']=='every1'],'n_registered')
    values['SeedGroupFinding'] = (
        f"Passing seeds improve from {passing['end']['pos']:.2f} cm with end-only BA to {passing['every1']['pos']:.2f} cm with every-image BA. "
        f"Among the {rescued['valid_seeds']} of {rescued['total_seeds']} point-count seeds that grow, the same change reduces median position error from {point_end['pos']:.2f} to {rescued['pos']:.2f} cm. "
        f"Pair $(0,23)$ also increases registration from {partial_end:.0f} to {partial_every:.0f} images. "
        f"The small-angle group reaches {angle['pos']:.2f} cm with every-image BA, though individual seeds differ.")
    (DATA/'seed_group_summary.json').write_text(json.dumps(group_summary,indent=2)+'\n')

    calrows=[]
    for intr,label in [('gt','Supplied'),('estimated','COLMAP estimate')]:
        # Current runner calls the estimated handoff 'colmap'.
        if intr == 'estimated':
            alternatives={r['intrinsics'] for r in calibration['runs']}-{'gt'}
            if len(alternatives)!=1:raise ValueError(alternatives)
            intr=alternatives.pop()
        for schedule in ['none','end']:
            runs=repeated(calibration['runs'],5,intrinsics=intr,schedule=schedule)
            if label=='COLMAP estimate' and schedule=='end':
                values['EstimatedEndPosition']=f"{med(runs,'position_median',100):.2f}"
            calrows.append([label,LABELS[schedule]]+[f'{med(runs,k,s):.{n}f}' for k,s,n in
                [('position_median',100,2),('position_max',100,2),('rotation_median_deg',1,3),
                 ('scan_median',100,2),('scan_mean',100,2),('accuracy_5cm',100,1)]])
    table('intrinsics','llrrrrrr',r'Intrinsics & BA & Pos. med & Pos. max & Rot. med & Scan med & Scan mean & Acc. 5 cm',calrows,
          r'Calibration comparison: medians over five runs. Position and point-to-scan distances are in cm, rotation in degrees, and accuracy in \%. Intrinsics are fixed during our BA.', 'tab:intrinsics')

    orderrows=[]
    for window in [3,5]:
        order=load(f'courtyard_order_experiment_window{window}.json')['runs']
        for ordering,macro in [('original','Original'),('shuffled','Shuffled')]:
            rows=repeated(order,5,matching='sequential',order=ordering,schedule='none')
            values[f'Window{["Zero","One","Two","Three","Four","Five"][window]}{macro}Reg']=f"{med(rows,'n_registered'):.0f}"
        for matching in ['exhaustive','sequential']:
            if matching=='exhaustive' and window==5:continue
            for ordering in ['original','shuffled']:
                for schedule in ['none','end']:
                    runs=repeated(order,5,matching=matching,order=ordering,schedule=schedule)
                    orderrows.append([('Exhaustive' if matching=='exhaustive' else f'Sequential ({window})'),ordering.capitalize(),LABELS[schedule],
                        f"{med(runs,'n_registered'):.0f}/38",f"{med(runs,'position_median',100):.2f}",f"{med(runs,'rotation_median_deg'):.3f}"])
    table('order','lllrrr',r'Matching (window) & Order & BA & Registered & Pos. med (cm) & Rot. med ($^\circ$)',orderrows,
          'Image-order comparison: medians over five runs; shuffled conditions use five permutations. Errors describe only the registered cameras.', 'tab:order')

    toprows=[]
    for pair in sorted({tuple(r['pair']) for r in top},key=lambda p:next(r['rank'] for r in top if tuple(r['pair'])==p)):
        runs=[r for r in top if tuple(r['pair'])==pair]
        cells=[str(pair),str(runs[0]['rank']),'Yes' if runs[0]['passed'] else 'No']
        for key,scale,fmt in [('position_median_cm',1,'.2f'),('scan_median_cm',1,'.2f'),('within_5cm',100,'.1f')]:
            cells.append(' / '.join(format(med(repeated(runs,3,schedule=s),key,scale),fmt) for s in ['none','end','every1']))
        toprows.append(cells)
    table('top10','lrrlll',r'Pair & Rank & Pass & Pos. med (cm) & Scan med (cm) & Acc. 5 cm (\%)',toprows,
          'Top-ten candidates, medians over three runs. Each triplet gives no BA / end-only BA / every-image BA. Scan median is the one-sided point-to-scan distance.', 'tab:top10')

    barows=[]
    for schedule in ['none','end','every5','every1']:
        runs=repeated(ba,5,schedule=schedule)
        barows.append([LABELS[schedule]]+[f'{med(runs,k,s):.{n}f}' for k,s,n in
            [('ba_runs',1,0),('reprojection_mean_px',1,3),('position_median_cm',1,2),
             ('position_max_cm',1,2),('rotation_median_deg',1,3),('scan_median_cm',1,2),('within_2cm',100,1),('within_5cm',100,1),('within_10cm',100,1)]])
    table('ba_schedule','lrrrrrrrrr',r'Schedule & BA & Reproj. & Pos. med & Pos. max & Rot. & Scan med & Acc. 2 & Acc. 5 & Acc. 10',barows,
          r'Schedule metrics: medians over five runs. Reprojection is in pixels; camera-position and point-to-scan distances are in cm; rotation is in degrees; accuracy at 2, 5 and 10 cm is in \%. All runs register 38 images.', 'tab:ba_schedule')
    (HERE/'results_values.tex').write_text('% Generated by generate_tables.py\n'+''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in values.items()))
    print('Generated eight tables and report values from',DATA)


if __name__=='__main__':
    main()
