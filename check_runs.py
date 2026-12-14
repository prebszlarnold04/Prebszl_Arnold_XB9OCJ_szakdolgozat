"""
check_runs.py - a meglévő D futások (alapból runs/cv_run/42..46) konfigurációjának ellenőrzése.

Minden <runs>/<seed>/summary.json 'cfg' mezőjét összeveti a D ág elvárt konfigurációjával
(exp_arms.py, train_cpd.CFG), és jelzi az eltéréseket, különösen:
  * cross_attn_bias, roi_mode, use_self_attention, kemény negatív szorzók, zone_balance, augmentáció
  * fold_seed: az új protokollban a fold-felosztást a seed vezérli (fold_seed == seed). A korábbi
    train_cpd.py fix fold_seed=42-vel futott -> ezek a futások (a 42-es kivételével) más
    felosztáson készültek, az új protokoll ágaival nem összevethetők.
  * zone_map: létezik-e még, és egyezik-e a mostani zone_map.npz-vel (md5)
  * labels CSV és npz mappa

Használat:
  python check_runs.py --runs runs/cv_run --npz-dir "<...>"
  python check_runs.py --runs runs/cv_run --npz-dir "<...>" --adopt runs/exp
      -> a protokollnak megfelelő futásokat (fold_seed == seed, eltérés nélkül) átmásolja
         <exp>/D/<seed>/ alá (Fold és p_scene oszloppal kiegészítve), hogy ne kelljen újrafuttatni
"""
import os
import json
import shutil
import argparse
import numpy as np
import pandas as pd

import train_cpd as tc
from exp_arms import get_arm
import exp_data as ed

SEEDS = [42, 43, 44, 45, 46]


def expected_d():
    spec = get_arm('D')
    e = {'model': 'zone', 'n_splits': tc.CFG['n_splits'],
         'model_kwargs.roi_mode': spec['model_kwargs']['roi_mode'],
         'model_kwargs.cross_attn_bias': spec['model_kwargs']['cross_attn_bias'],
         'model_kwargs.use_self_attention': spec['model_kwargs']['use_self_attention'],
         'hard_neg_neighbor_weight': spec['hard_neg_neighbor_weight'],
         'hard_neg_object_weight': spec['hard_neg_object_weight'],
         'zone_balance': tc.CFG['zone_balance'], 'augment': tc.CFG['augment'],
         'untrained_zone_weight': tc.CFG['untrained_zone_weight'],
         'epochs': tc.CFG['epochs'], 'patience': tc.CFG['patience'], 'lr': tc.CFG['lr'],
         'weight_decay': tc.CFG['weight_decay'], 'batch_size': tc.CFG['batch_size'],
         'threshold': tc.CFG['threshold'], 'tune_threshold': False,
         'input_keys': ['spatial', 'resp_power', 'resp_ratio']}
    for k, v in tc.CFG['aug'].items():
        e[f'aug.{k}'] = v
    return e


def get(cfg, dotted):
    cur = cfg
    for p in dotted.split('.'):
        if not isinstance(cur, dict) or p not in cur:
            return '<hiányzik>'
        cur = cur[p]
    return cur


def same(a, b):
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return a == b or str(a) == str(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='runs/cv_run')
    ap.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    ap.add_argument('--npz-dir', default=None)
    ap.add_argument('--adopt', default=None, help='a megfelelő futások átvétele ebbe az exp gyökérbe (D ág)')
    a = ap.parse_args()
    exp = expected_d()
    cur_zm = os.path.join(a.npz_dir, 'zone_map.npz') if a.npz_dir else None
    cur_md5 = ed.file_md5(cur_zm)
    rows = []
    for s in a.seeds:
        sp = os.path.join(a.runs, str(s), 'summary.json')
        if not os.path.exists(sp):
            rows.append({'seed': s, 'status': 'NINCS summary.json', 'deviations': ''})
            continue
        cfg = json.load(open(sp)).get('cfg', {})
        dev = [f'{k}={get(cfg, k)!r} (várt {v!r})' for k, v in exp.items() if not same(get(cfg, k), v)]
        fs = cfg.get('fold_seed', '<hiányzik>')
        proto = same(fs, s)
        if not proto:
            dev.append(f'fold_seed={fs!r} != seed {s}: az új protokoll szerint a seed vezérli a felosztást')
        if not same(cfg.get('seed'), s):
            dev.append(f"cfg.seed={cfg.get('seed')!r} != mappa {s}")
        zm = cfg.get('zone_map')
        md5 = ed.file_md5(zm) if zm else None
        if zm and not os.path.exists(zm):
            dev.append(f'zone_map nem található: {zm}')
        elif cur_md5 and md5 and md5 != cur_md5:
            dev.append(f'zone_map eltér a mostanitól (md5 {md5} vs {cur_md5}); régebbi kalibráció?')
        rows.append({'seed': s, 'status': 'OK' if not dev else 'ELTÉR', 'protocol_ok': proto,
                     'deviations': ' | '.join(dev)})
    rep = pd.DataFrame(rows)
    pd.set_option('display.max_colwidth', 400)
    print(rep.to_string(index=False))
    out = os.path.join(a.runs, 'config_check.csv')
    rep.to_csv(out, index=False)
    print(f'\n[+] {out}')

    if a.adopt:
        if not a.npz_dir:
            raise SystemExit('--adopt-hoz kell a --npz-dir (a foldok rekonstruálásához)')
        from exp_train import resolve_cfg, load_df, oof_frame
        for r in rows:
            if r['status'] != 'OK':
                continue
            s = r['seed']
            cfg = resolve_cfg('D', s, a.npz_dir, a.adopt)
            df = load_df(cfg)
            folds, fold_seed, df = ed.protocol_folds(df, cfg['n_splits'], s, 'seed')
            src = os.path.join(a.runs, str(s))
            oof = pd.read_csv(os.path.join(src, 'oof_predictions.csv'))
            fa = {df.iloc[i]['Filename']: k for k, (_, te) in enumerate(folds) for i in te}
            oof.insert(3, 'Fold', oof['Filename'].map(fa))
            seat_cols = [c for c in df.columns if c.startswith('Seat_')]
            oof = oof.merge(df[['Filename', 'Group'] + seat_cols], on='Filename', how='left')
            oof['p_scene'] = oof[[c for c in oof.columns if c.startswith('p_')]].max(axis=1)
            dst = cfg['out_dir']
            os.makedirs(dst, exist_ok=True)
            for f in os.listdir(src):
                if f.endswith(('.pth', '.json', '.csv')) and f != 'oof_predictions.csv':
                    shutil.copy2(os.path.join(src, f), dst)
            oof.to_csv(os.path.join(dst, 'oof_predictions.csv'), index=False)
            summ = json.load(open(os.path.join(src, 'summary.json')))
            summ.update(status='complete', arm='D', seed=s, fold_seed=fold_seed,
                        folds_hash=ed.folds_hash(df, folds), adopted_from=src,
                        input_keys=cfg['input_keys'])
            ed.save_json(summ, os.path.join(dst, 'summary.json'))
            # a futtató így késznek tekinti, és nem futtatja újra
            from exp_train import cfg_hash
            ed.save_json({'cfg_hash': cfg_hash(cfg), 'folds_hash': summ['folds_hash'], 'adopted': True},
                         os.path.join(dst, 'run_state.json'))
            print(f'[+] átvéve: {src} -> {dst}')


if __name__ == '__main__':
    main()
