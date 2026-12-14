"""
bootstrap_csoport.py - felvételcsoport-szintű (cluster) bootstrap a fő ágak OOF-predikcióiból.

A 99 felvételcsoportot (Group oszlop) visszatevéssel újramintavételezi (B ismétlés). Minden
mintán seedenként kiszámolja a mérőszámot (az ablakok a csoportjuk multiplicitásával
súlyozva), majd a seedek átlagát veszi. A 2,5. és a 97,5. percentilis a 95%-os intervallum.
Ugyanaz az újramintavételezés minden ágra, így a D-hez mért páros különbség intervalluma is
számolható. A definíciók az exp_metrics.py-éi (mikro-F1 0,5-ös küszöbön, kiegyensúlyozott
lokalizáció az egyszemélyes ablakokon, jelenet-AUROC a p_scene-ből).

Új tanítás nincs: csak a runs/exp/<ág>/<seed>/oof_predictions.csv fájlokat olvassa.
Használat: .venv/bin/python bootstrap_csoport.py [--B 2000] [--out runs/exp/_bootstrap]
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import exp_metrics as em

SEEDS = [42, 43, 44, 45, 46]
ROOT = 'runs/exp'
# ág -> (leírás, forrás). forrás: ('arm', név) | ('fusion', a, b) | ('dd',)
ARMS = {
    'D': ('arm', 'D'), 'A': ('arm', 'A'), 'I4': ('arm', 'I4'), 'F1': ('arm', 'F1'), 'F2': ('arm', 'F2'),
    'H1': ('arm', 'H1'), 'E6x_20': ('arm', 'E6x_20'), 'E1': ('arm', 'E1'), 'E4_0': ('arm', 'E4_0'),
    'D+I4': ('fusion', 'D', 'I4'), 'D+F2': ('fusion', 'D', 'F2'), 'D+D': ('dd',),
}


def load(arm, seed):
    return pd.read_csv(os.path.join(ROOT, arm, str(seed), 'oof_predictions.csv'))


def frame(spec, seed, seats):
    if spec[0] == 'arm':
        return load(spec[1], seed)
    if spec[0] == 'fusion':
        a, b = load(spec[1], seed), load(spec[2], seed)
    else:  # D+D: seed s és s + 5
        a, b = load('D', seed), load('D', seed + 5)
    zc = [f'p_{s}' for s in seats]
    m = a.merge(b[['Filename'] + zc], on='Filename', suffixes=('', '_b'))
    assert len(m) == len(a) == len(b)
    p = (m[zc].to_numpy(float) + m[[c + '_b' for c in zc]].to_numpy(float)) / 2
    m[zc] = p
    m['p_scene'] = p.max(1)
    return m.drop(columns=[c + '_b' for c in zc])


def prep(df, seats, groups):
    """Csoportonként összegzett elégséges statisztikák (mikro-F1, lokalizáció) + ablakszintű jelenet-adatok."""
    df = df.set_index('Filename').loc[groups['Filename']].reset_index()
    gi = groups['gidx'].to_numpy()
    G = groups['gidx'].max() + 1
    y = df[[f'Live_{s}' for s in seats]].to_numpy() > 0
    out = {'y_any': y.any(1), 'gi': gi}
    out['p_scene'] = df['p_scene'].to_numpy(float) if 'p_scene' in df.columns and df['p_scene'].notna().all() \
        else df[[f'p_{s}' for s in seats]].to_numpy(float).max(1)
    zc = [f'p_{s}' for s in seats]
    if all(c in df.columns for c in zc) and df[zc].notna().all().all():
        p = df[zc].to_numpy(float)
        pr = p >= 0.5
        tp = (y & pr).sum(1)
        fp = (~y & pr).sum(1)
        fn = (y & ~pr).sum(1)
        out['cnt'] = np.stack([np.bincount(gi, w, G) for w in (tp, fp, fn)], 1)  # G x 3
        single = y.sum(1) == 1
        t = y.argmax(1)
        hit = single & (p.argmax(1) == t)
        Z = len(seats)
        out['loc_n'] = np.stack([np.bincount(gi[single & (t == z)], minlength=G) for z in range(Z)], 1)
        out['loc_h'] = np.stack([np.bincount(gi[hit & (t == z)], minlength=G) for z in range(Z)], 1)
    return out


def metrics(st, mult):
    """mult: csoportonkénti multiplicitás (G,). Visszaad: dict mikro-F1, lokalizáció, jelenet-AUROC."""
    r = {}
    if 'cnt' in st:
        tp, fp, fn = mult @ st['cnt']
        r['micro_f1'] = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        n = mult @ st['loc_n']
        h = mult @ st['loc_h']
        with np.errstate(invalid='ignore', divide='ignore'):
            r['localization_balanced'] = float(np.nanmean(np.where(n > 0, h / n, np.nan)))
    w = mult[st['gi']]
    keep = w > 0
    ya, ps, ww = st['y_any'][keep], st['p_scene'][keep], w[keep]
    r['scene_auroc'] = roc_auc_score(ya, ps, sample_weight=ww) if 0 < ya.sum() < len(ya) else np.nan
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=2000)
    ap.add_argument('--out', default=os.path.join(ROOT, '_bootstrap'))
    ap.add_argument('--rng', type=int, default=20261111)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ref = load('D', 42)
    seats = em.seats_from_columns(ref)
    groups = ref[['Filename', 'Group']].copy()
    groups['gidx'] = groups['Group'].astype('category').cat.codes
    G = groups['gidx'].max() + 1
    print(f'{len(groups)} ablak, {G} felvételcsoport, zónák: {seats}')

    stats = {arm: [prep(frame(spec, s, seats), seats, groups) for s in SEEDS] for arm, spec in ARMS.items()}

    # pontbecslés (mult = 1) ellenőrzésként
    point = {arm: pd.DataFrame([metrics(st, np.ones(G)) for st in sts]).mean() for arm, sts in stats.items()}

    rng = np.random.default_rng(a.rng)
    rows = []
    for b in range(a.B):
        mult = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        for arm, sts in stats.items():
            m = pd.DataFrame([metrics(st, mult) for st in sts]).mean()
            rows.append({'b': b, 'arm': arm, **m.to_dict()})
        if (b + 1) % 250 == 0:
            print(f'  {b + 1}/{a.B}', flush=True)
    bs = pd.DataFrame(rows)
    bs.to_csv(os.path.join(a.out, 'bootstrap_samples.csv'), index=False)

    mets = ['micro_f1', 'localization_balanced', 'scene_auroc']
    dref = bs[bs.arm == 'D'].set_index('b')
    res = []
    for arm in ARMS:
        x = bs[bs.arm == arm].set_index('b')
        for m in mets:
            if x[m].isna().all():
                continue
            lo, hi = np.nanpercentile(x[m], [2.5, 97.5])
            rec = {'arm': arm, 'metric': m, 'point': point[arm][m], 'ci_lo': lo, 'ci_hi': hi}
            if arm != 'D':
                d = x[m] - dref[m]
                rec.update({'diff_point': point[arm][m] - point['D'][m],
                            'diff_lo': np.nanpercentile(d, 2.5), 'diff_hi': np.nanpercentile(d, 97.5),
                            'p_boot_le0': float((d <= 0).mean()), 'p_boot_ge0': float((d >= 0).mean())})
            res.append(rec)
    res = pd.DataFrame(res)
    res.to_csv(os.path.join(a.out, 'bootstrap_ci.csv'), index=False)
    pd.set_option('display.width', 200)
    print(res.round(3).to_string())


if __name__ == '__main__':
    main()
