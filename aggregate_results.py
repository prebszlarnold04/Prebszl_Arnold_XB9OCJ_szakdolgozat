"""
aggregate_results.py - az összes (ág, seed) futás összesítése az OOF-predikciókból.

Csak pandas + scikit-learn kell (torch nem): a metrikákat a CSV-kből számolja újra
(exp_metrics.py, ugyanazok a definíciók, mint a train_cpd.zone_report-ban).

Kimenetek (<out>, alapból <root>/_aggregate):
  results_long.csv           arm, seed, fold, zone, metric, value  (fold = 0..4 vagy 'oof',
                             zone = ülés vagy 'all')
  results_by_seed.csv        seed-szintű tábla (a szórás-ábrához): seedenként az OOF-metrikák
  results_by_arm.csv         ágankénti átlag és szórás a seedek között (seedenként számolt OOF-ból)
  results_by_arm.md          kész Markdown tábla (a dolgozat fő eredménytáblájának oszlopaival)
  results_scene_level.md     jelenetszintű tábla (minden ág, az A-val összevethető)
  results_supplementary.md   kiegészítő mérőszámok (makró accuracy/precision/F1, zóna-AUROC, triviális baseline, ...)
  results_by_zone.md/.csv    zónánkénti tábla ágankként (recall, precision, F1, specificitás, AUROC, tárgy-FP)
  confusion_<ág>.csv         zónánkénti TP/FP/FN/TN, seedenként és összegezve
  localization_<ág>.csv      lokalizációs mátrix (egyszemélyes ablakok, valós ülés x legvalószínűbb
                             zóna), a seedeken összegzett darabszám és sornormált arány
  pointcloud_info_loss_<ág>.csv  F ágaknál: az információvesztés seedenként és átlagosan

Használat:
  python aggregate_results.py --root runs/exp
  python aggregate_results.py --root runs/exp --decimal-point     # tizedespont a Markdownban
"""
import os
import glob
import json
import argparse
import numpy as np
import pandas as pd

import exp_metrics as em

try:
    from exp_arms import ALIASES, DEFAULT_ORDER, get_arm
except ImportError:                     # önállóan, a kísérleti kód nélkül is fusson
    ALIASES, DEFAULT_ORDER = {'E4_6': 'D'}, []
    get_arm = None

TABLE_COLS = [  # (kulcs, Markdown fejléc, forrás)
    ('micro_f1', 'Mikro-F1', 'metric'),
    ('micro_accuracy', 'Accuracy (mikró)', 'metric'),
    ('micro_precision', 'Precision (mikró)', 'metric'),
    ('macro_recall', 'Makro-recall', 'metric'),
    ('micro_specificity', 'Specificitás (zóna, mikró)', 'metric'),
    ('localization_balanced', 'Lokalizáció (kiegyens.)', 'metric'),
    ('scene_auroc_living_vs_not', 'Jelenet-AUROC', 'metric'),
    ('fp_rate_object_max', 'Legrosszabb zóna tárgy-FP (zónaszint)', 'metric'),
    ('scene_far_object', 'Jelenet tárgy-FP (jelenetszint)', 'metric'),
    ('params', 'Paraméter', 'res'),
    ('flops', 'FLOPs', 'res'),
    ('cpu_ms_median', 'Inferencia (CPU, ms)', 'res'),
    ('cfar_ms_median', 'CFAR (CPU, ms)', 'res'),
    ('input_bytes', 'Bemenet (B)', 'res'),
]
EXTRA_SCENE = ['scene_sensitivity', 'scene_specificity', 'scene_precision', 'scene_f1', 'scene_far_object',
               'scene_far_empty', 'micro_recall', 'micro_precision', 'macro_f1', 'macro_specificity',
               'localization_acc', 'micro_accuracy', 'macro_accuracy', 'macro_precision', 'macro_auroc_all',
               'micro_balanced_acc', 'trivial_all_empty_acc', 'localization_majority_baseline']
# kiegészítő tábla (results_supplementary.md): minden ág, a fő táblában nem szereplő zónaszintű és jelenetszintű mérőszámok
SUPP_COLS = [('trivial_all_empty_acc', 'Triv. accuracy (mind üres)'), ('macro_accuracy', 'Accuracy (makró)'),
             ('macro_precision', 'Precision (makró)'), ('micro_recall', 'Recall (mikró)'),
             ('macro_f1', 'F1 (makró)'), ('micro_balanced_acc', 'Kiegyens. acc. (mikró)'),
             ('macro_auroc_all', 'AUROC (zóna, makró)'), ('localization_majority_baseline', 'Lokalizáció: többségi baseline'),
             ('scene_precision', 'Jelenet precision'), ('scene_n_living', 'n élő ablak'),
             ('scene_n_object', 'n tárgy ablak'), ('scene_n_empty', 'n üres ablak')]
ZONE_COLS = [('recall', 'Recall'), ('precision', 'Precision'), ('f1', 'F1'), ('specificity', 'Specificitás'),
             ('auroc', 'AUROC'), ('fp_rate_object', 'Tárgy-FP (zóna)')]


def find_runs(root):
    runs = []
    for sp in sorted(glob.glob(os.path.join(root, '*', '*', 'summary.json'))):
        arm_dir, seed_dir = os.path.split(os.path.dirname(sp))
        arm = os.path.basename(arm_dir)
        if arm.startswith('_'):
            continue
        try:
            s = json.load(open(sp))
        except json.JSONDecodeError:
            continue
        if s.get('status') != 'complete':
            continue
        oof = os.path.join(os.path.dirname(sp), 'oof_predictions.csv')
        if os.path.exists(oof):
            runs.append({'arm': arm, 'seed': int(s.get('seed', seed_dir)), 'dir': os.path.dirname(sp),
                         'summary': s, 'oof': oof})
    return runs


def arm_sort_key(arm):
    base = arm.split('_R')[0] if arm.split('_')[-1] in ('R1', 'R2') else arm
    try:
        return (DEFAULT_ORDER.index(base), arm)
    except ValueError:
        return (999, arm)


INPUT_LABELS = {
    'pc_feat+pc_valid+pc_zone': 'pontfelhő (K=64 x 5)',
    'spatial+resp_power+resp_ratio+pc_feat+pc_valid+pc_zone': 'térképek + pontfelhő',
    'spatial+liveness+resp_power+resp_ratio+spatial_static': '6 kézi jellemző',
}


def input_label(keys):
    return INPUT_LABELS.get(keys, keys)


def fmt(m, s, dec_comma=True, nd=3):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return '–'
    txt = f'{m:.{nd}f}' + ('' if s is None or np.isnan(s) else f' ± {s:.{nd}f}')
    return txt.replace('.', ',') if dec_comma else txt


def fmt_int(v, dec_comma=True):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '–'
    t = f'{int(round(v)):,}'
    return t.replace(',', ' ') if dec_comma else t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='runs/exp')
    ap.add_argument('--out', default=None)
    ap.add_argument('--threshold', type=float, default=0.5)
    ap.add_argument('--decimal-point', action='store_true', help='tizedespont vesszö helyett a Markdownban')
    a = ap.parse_args()
    out = a.out or os.path.join(a.root, '_aggregate')
    os.makedirs(out, exist_ok=True)
    runs = find_runs(a.root)
    if not runs:
        raise SystemExit(f'Nincs kész futás itt: {a.root}')
    # aliasok: az azonos konfigurációjú ág a hivatkozott ág futásait kapja
    present = {r['arm'] for r in runs}
    for alias, target in ALIASES.items():
        for suffix in ('', '_R1', '_R2', '_R1_R2'):
            if alias + suffix not in present and target + suffix in present:
                runs += [dict(r, arm=alias + suffix, alias_of=target + suffix)
                         for r in runs if r['arm'] == target + suffix]

    long_rows, seed_rows = [], []
    conf_rows, loc_mats, info_rows = {}, {}, {}
    for r in runs:
        df = pd.read_csv(r['oof'])
        seats = em.seats_from_columns(df)
        scene_only = bool(r['summary'].get('cfg', {}).get('model') == 'baseline')
        folds = sorted(df['Fold'].unique()) if 'Fold' in df.columns else []
        for fold in folds + ['oof']:
            sub = df if fold == 'oof' else df[df['Fold'] == fold]
            table, glob_m = em.all_metrics(sub, a.threshold, seats, scene_only=scene_only)
            for k, v in glob_m.items():
                long_rows.append((r['arm'], r['seed'], fold, 'all', k, v))
            if table is not None:
                for _, row in table.iterrows():
                    for k in ['recall', 'precision', 'f1', 'specificity', 'auroc', 'balanced_acc',
                              'fp_rate_object', 'fp_rate_empty_car', 'TP', 'FP', 'FN', 'TN', 'pos_windows']:
                        long_rows.append((r['arm'], r['seed'], fold, row['zone'], k, float(row[k])))
            if fold == 'oof':
                res = r['summary'].get('resources') or {}
                rp = os.path.join(os.path.dirname(r['dir']), 'resources.json')
                if not res and os.path.exists(rp):
                    res = json.load(open(rp))
                seed_rows.append({'arm': r['arm'], 'seed': r['seed'], **glob_m,
                                  'params': res.get('params', r['summary'].get('n_params')),
                                  'flops': res.get('flops'), 'cpu_ms_median': res.get('cpu_ms_median'),
                                  'cfar_ms_median': res.get('cfar_ms_median'),
                                  'input_bytes': res.get('input_bytes'),
                                  'input_keys': '+'.join(r['summary'].get('input_keys') or []),
                                  'scene_level_only': scene_only,
                                  'avg_points_per_window': res.get('avg_points_per_window'),
                                  'alias_of': r.get('alias_of', '')})
                if table is not None:
                    conf_rows.setdefault(r['arm'], []).append(
                        table[['zone', 'TP', 'FP', 'FN', 'TN']].assign(seed=r['seed']))
                    y = sub[[f'Live_{s}' for s in seats]].to_numpy()
                    p = sub[[f'p_{s}' for s in seats]].to_numpy()
                    m = em.localization_matrix(y, p, seats)
                    loc_mats[r['arm']] = m if r['arm'] not in loc_mats else loc_mats[r['arm']] + m
        il = os.path.join(r['dir'], 'pointcloud_info_loss.csv')
        if os.path.exists(il):
            info_rows.setdefault(r['arm'], []).append(pd.read_csv(il).assign(seed=r['seed']))

    long = pd.DataFrame(long_rows, columns=['arm', 'seed', 'fold', 'zone', 'metric', 'value'])
    long.to_csv(os.path.join(out, 'results_long.csv'), index=False)
    by_seed = pd.DataFrame(seed_rows).sort_values(['arm', 'seed'], key=lambda c: c.map(
        lambda v: arm_sort_key(v) if isinstance(v, str) else v))
    by_seed.to_csv(os.path.join(out, 'results_by_seed.csv'), index=False)

    metric_keys = list(dict.fromkeys([k for k, _, src in TABLE_COLS if src == 'metric'] + EXTRA_SCENE
                                     + [k for k, _ in SUPP_COLS]))
    agg_rows = []
    for arm, g in by_seed.groupby('arm'):
        row = {'arm': arm, 'n_seeds': len(g), 'seeds': ' '.join(map(str, sorted(g['seed']))),
               'input_keys': g['input_keys'].iloc[0], 'scene_level_only': bool(g['scene_level_only'].iloc[0]),
               'alias_of': g['alias_of'].iloc[0]}
        for k in metric_keys:
            v = pd.to_numeric(g.get(k), errors='coerce') if k in g else pd.Series(dtype=float)
            row[f'{k}_mean'] = float(v.mean()) if len(v.dropna()) else float('nan')
            row[f'{k}_std'] = float(v.std(ddof=1)) if len(v.dropna()) > 1 else float('nan')
        for k in ['params', 'flops', 'cpu_ms_median', 'cfar_ms_median', 'input_bytes', 'avg_points_per_window']:
            v = pd.to_numeric(g[k], errors='coerce') if k in g else pd.Series(dtype=float)
            row[k] = float(v.median()) if v.notna().any() else float('nan')
        if get_arm is not None:
            try:
                row['paradigm'] = get_arm(arm.split('_R')[0] if arm.endswith(('_R1', '_R2')) else arm)['paradigm']
            except KeyError:
                row['paradigm'] = ''
        agg_rows.append(row)
    by_arm = pd.DataFrame(agg_rows)
    by_arm = by_arm.iloc[sorted(range(len(by_arm)), key=lambda i: arm_sort_key(by_arm['arm'].iloc[i]))]
    by_arm.to_csv(os.path.join(out, 'results_by_arm.csv'), index=False)

    # ---- Markdown
    dc = not a.decimal_point
    head = ['Ág', 'Bemenet', 'n'] + [h for _, h, _ in TABLE_COLS]
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join(['---'] * len(head)) + '|']
    for _, r in by_arm.iterrows():
        cells = [r['arm'] + (f" (= {r['alias_of']})" if r['alias_of'] else ''), input_label(r['input_keys']),
                 str(r['n_seeds'])]
        for k, _, src in TABLE_COLS:
            if src == 'metric':
                cells.append(fmt(r[f'{k}_mean'], r[f'{k}_std'], dc))
            elif k == 'flops':
                v = r[k]
                cells.append('–' if np.isnan(v) else (f'{v / 1e9:.3f} G' if v >= 1e7 else f'{v / 1e6:.3f} M')
                             .replace('.', ',' if dc else '.'))
            elif k in ('cpu_ms_median', 'cfar_ms_median'):
                cells.append(fmt(r[k], None, dc, nd=2))
            else:
                cells.append(fmt_int(r[k], dc))
        lines.append('| ' + ' | '.join(cells) + ' |')
    note = ['', f'Átlag ± szórás a seedek között (ddof = 1; seedenként számolt, poolozott out-of-fold metrikák, '
                f'küszöb {a.threshold:g}). A szórás a fold-felosztás és az inicializálás változásából jön; ugyanaz az '
                'ablak- és felvételhalmaz van minden seed alatt, ezért nem adat-mintavételi bizonytalanság.',
            'Zónaszintű oszlopok (Mikro-F1, Accuracy, Precision, Specificitás, Makro-recall): az ablak x zóna döntéseken, '
            'a zónák poolozásával (mikró). A makró-recall a zónák recall-jának egyszerű átlaga.',
            '**Legrosszabb zóna tárgy-FP (zónaszint):** zónánként azon ablakok pozitív predikciós aránya, ahol az adott '
            'zónában tárgy/bábu/gyerekülés van (nem élő ember); az oszlop ezek maximuma a zónák felett. A nevezőben '
            'olyan ablakok is vannak, ahol egy *másik* zónában élő ember ül, ezért szomszédzóna-keveredést is mér. '
            'Nem jelenetszintű téves riasztás.',
            '**Jelenet tárgy-FP (jelenetszint):** a Scene_Class = Object jelenetek ablakainak azon aránya, ahol a '
            'jelenetpontszám (a zónavalószínűségek maximuma) >= küszöb. Ez az ágak között (az A-val is) összevethető.',
            'Az inferenciaidő CPU-n, batch = 1, 20 mérés mediánja. A bemeneti adatméret float32 ábrázolásban, egy ablakra.',
            'A CFAR oszlop a pontfelhő-ágaknál a pontkinyerés (CA-CFAR, K = 64 pont) ideje ablakonként, a hálózat '
            'inferenciaidejéhez adandó; a sűrű térképek előállítása (nyalábformálás, légzéssáv-számítás) '
            'a sűrű és a ritka ágnál közös, ezért egyik időben sincs benne.',
            'Az A ág jelenetszintű: a zónaszintű oszlopai (–) nem értelmezettek, a jelenetszintű mérőszámai a '
            'results_scene_level.md-ben vannak.']
    if (by_arm['arm'] == 'B').any():
        note.append('A B ág bemenete spatial + liveness (a többi térképes ágé spatial + resp_power + resp_ratio).')
    with open(os.path.join(out, 'results_by_arm.md'), 'w') as f:
        f.write('\n'.join(lines + note) + '\n')

    # ---- jelenetszintű kiegészítő Markdown (minden ág, az A-val összevethető)
    sc_keys = [('scene_auroc_living_vs_not', 'AUROC'), ('scene_sensitivity', 'Érzékenység'),
               ('scene_specificity', 'Specificitás (jelenet)'), ('scene_f1', 'F1'),
               ('scene_far_object', 'Téves riasztás (tárgy/bábu)'), ('scene_far_empty', 'Téves riasztás (üres)')]
    sl = ['| Ág | ' + ' | '.join(h for _, h in sc_keys) + ' |', '|' + '|'.join(['---'] * (len(sc_keys) + 1)) + '|']
    for _, r in by_arm.iterrows():
        sl.append(f"| {r['arm']} | " + ' | '.join(fmt(r[f'{k}_mean'], r[f'{k}_std'], dc) for k, _ in sc_keys) + ' |')
    with open(os.path.join(out, 'results_scene_level.md'), 'w') as f:
        f.write('\n'.join(sl) + '\n\nJelenetpontszám: a zónavalószínűségek maximuma (A ágnál a logisztikus regresszió kimenete). '
                'A "jelenet" itt egy 80 frame-es ablak. Pozitív: bárhol élő ember; negatív: tárgy vagy üres. '
                'A specificitás itt jelenetszintű, nem azonos a results_by_arm.md zónaszintű specificitásával.\n')

    # ---- kiegészítő Markdown (minden ág): a fő táblában nem szereplő mérőszámok
    def cell(r, k):
        if k.startswith('scene_n_'):
            return fmt_int(r[f'{k}_mean'], dc)
        return fmt(r[f'{k}_mean'], r[f'{k}_std'], dc)
    sup = ['| Ág | ' + ' | '.join(h for _, h in SUPP_COLS) + ' |', '|' + '|'.join(['---'] * (len(SUPP_COLS) + 1)) + '|']
    for _, r in by_arm.iterrows():
        sup.append(f"| {r['arm']} | " + ' | '.join(cell(r, k) for k, _ in SUPP_COLS) + ' |')
    with open(os.path.join(out, 'results_supplementary.md'), 'w') as f:
        f.write('\n'.join(sup) + '\n\nA triviális accuracy az "minden zónában üres" prediktor pontossága; az accuracy-t ehhez kell '
                'viszonyítani. Az AUROC (zóna, makró) a zónánkénti AUROC-k átlaga.\n')

    # ---- zónánkénti tábla ágankként (seedek átlaga ± szórása a poolozott OOF-ból)
    zl = long[(long['fold'] == 'oof') & (long['zone'] != 'all') & long['metric'].isin([k for k, _ in ZONE_COLS] + ['pos_windows'])]
    if len(zl):
        zl = zl.assign(value=pd.to_numeric(zl['value'], errors='coerce'))
        zs = zl.groupby(['arm', 'zone', 'metric'], sort=False)['value'].agg(['mean', lambda v: v.std(ddof=1)]).reset_index()
        zs.columns = ['arm', 'zone', 'metric', 'mean', 'std']
        zs.to_csv(os.path.join(out, 'results_by_zone.csv'), index=False)
        zmd = ['| Ág | Zóna | ' + ' | '.join(h for _, h in ZONE_COLS) + ' | n pozitív ablak |',
               '|' + '|'.join(['---'] * (len(ZONE_COLS) + 3)) + '|']
        zi = zs.set_index(['arm', 'zone', 'metric'])
        arm_order = [x for x in by_arm['arm'] if x in set(zs['arm'])]
        for arm in arm_order:
            for zone in zs[zs['arm'] == arm]['zone'].drop_duplicates():
                def g(m, col):
                    try:
                        return zi.loc[(arm, zone, m), col]
                    except KeyError:
                        return float('nan')
                zmd.append(f'| {arm} | {zone} | ' + ' | '.join(fmt(g(k, 'mean'), g(k, 'std'), dc) for k, _ in ZONE_COLS)
                           + f" | {fmt_int(g('pos_windows', 'mean'), dc)} |")
        with open(os.path.join(out, 'results_by_zone.md'), 'w') as f:
            f.write('\n'.join(zmd) + '\n\nSeedek közötti átlag ± szórás (ddof = 1), poolozott out-of-fold, küszöb '
                    f'{a.threshold:g}. A "Tárgy-FP (zóna)" azon ablakok pozitív aránya, ahol az adott zónában tárgy/bábu/gyerekülés van. '
                    'A kevés pozitív ablakú zónák (D, FP) értékei bizonytalanabbak.\n')

    for arm, parts in conf_rows.items():
        c = pd.concat(parts)
        tot = c.groupby('zone', sort=False)[['TP', 'FP', 'FN', 'TN']].sum().reset_index().assign(seed='sum')
        pd.concat([c, tot]).to_csv(os.path.join(out, f'confusion_{arm}.csv'), index=False)
    for arm, m in loc_mats.items():
        norm = m.div(m.sum(axis=1).replace(0, np.nan), axis=0).round(4)
        pd.concat({'count_sum_over_seeds': m, 'row_normalized': norm}).to_csv(
            os.path.join(out, f'localization_{arm}.csv'))
    for arm, parts in info_rows.items():
        c = pd.concat(parts)
        mean = c.groupby('zone', sort=False)['frac_with_point_in_zone'].agg(['mean', 'std']).reset_index()
        c.to_csv(os.path.join(out, f'pointcloud_info_loss_{arm}.csv'), index=False)
        mean.to_csv(os.path.join(out, f'pointcloud_info_loss_{arm}_mean.csv'), index=False)

    print(f'[+] {len(runs)} futás, {by_arm.shape[0]} ág -> {out}')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()