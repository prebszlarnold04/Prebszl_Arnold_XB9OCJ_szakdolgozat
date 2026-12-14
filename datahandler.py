"""
datahandler.py – ablak-npz betöltés, normalizálás (csak train foldból), csoportos foldok, Dataset.

Az extraktor (aggregated_dataset_extractor.py) kulcsai ablakonként:
  spatial        (T, R, AZ)  mikromozgás range-azimut, dB
  spatial_el     (T, R, EL)  mikromozgás range-eleváció, dB
  spatial_static (T, R, AZ)  statikus range-azimut, dB
  liveness       (T, R)      range-idő mikromozgás, dB
  resp_power     (R, EL, AZ) légzéssáv-teljesítmény, dB
  resp_ratio     (R, EL, AZ) légzés-periodicitás 0..1
"""
import os
import json
import numpy as np

from label_parser_zala import zone_targets, zone_objects

STALE_KEYS = {'ram_static', 'ram_dynamic', 'rem_dynamic'}   # a korábbi (első v2) extraktor kulcsai
TIME_KEYS = {'spatial', 'spatial_el', 'spatial_static', 'liveness'}   # 0. tengely = idő


def load_npz(path, keys):
    with np.load(path) as d:
        files = set(d.files)
        if STALE_KEYS & files and not set(keys) <= files:
            raise RuntimeError(f'{path}: az ELSŐ v2 extraktor kimenete (kulcsok: {sorted(files)}). '
                               f'Futtasd újra a generate_pseudo_dataset_v2.py-t!')
        missing = [k for k in keys if k not in files]
        if missing:
            raise KeyError(f'{path}: hiányzó kulcsok {missing}; elérhető: {sorted(files)}')
        return {k: d[k].astype(np.float32) for k in keys}


# Normalizálás: range-binenkénti átlag/szórás, csak a train fold fájljaiból.
# A dB-térképek a távolsággal erősen csökkennek; a binenkénti (de az egész train halmazra közös)
# statisztika ezt kiegyenlíti, az ablakok közötti abszolút különbségek viszont megmaradnak.
# (A régi clip(0,60)/60 az új, ~27-95 dB-es értékeknél telítődne.)
RANGE_AXIS = {'spatial': 1, 'spatial_el': 1, 'spatial_static': 1, 'liveness': 1, 'resp_power': 0, 'resp_ratio': 0}


def compute_norm_stats(files, npz_dir, keys, max_files=400, seed=0):
    rng = np.random.default_rng(seed)
    files = list(files)
    if len(files) > max_files:
        files = list(rng.choice(files, max_files, replace=False))
    acc = {k: [0.0, 0.0, 0] for k in keys}
    for f in files:
        d = load_npz(os.path.join(npz_dir, f), keys)
        for k, x in d.items():
            ax = RANGE_AXIS.get(k, 0)
            xr = np.moveaxis(x, ax, 0).reshape(x.shape[ax], -1)     # (R, ...)
            acc[k][0] = acc[k][0] + xr.sum(1)
            acc[k][1] = acc[k][1] + (xr.astype(np.float64) ** 2).sum(1)
            acc[k][2] += xr.shape[1]
    stats = {}
    for k, (s, s2, n) in acc.items():
        mean = s / n
        std = np.sqrt(np.maximum(s2 / n - mean ** 2, 1e-6))
        stats[k] = {'mean': mean.astype(np.float32).tolist(), 'std': std.astype(np.float32).tolist()}
    return stats


def normalize(x, key, stats, clip=6.0):
    ax = RANGE_AXIS.get(key, 0)
    shape = [1] * x.ndim
    shape[ax] = -1
    m = np.asarray(stats[key]['mean'], np.float32).reshape(shape)
    s = np.asarray(stats[key]['std'], np.float32).reshape(shape)
    return np.clip((x - m) / s, -clip, clip)


def save_stats(stats, path):
    with open(path, 'w') as f:
        json.dump(stats, f)


# Foldok: csoportos (Group = jelenet) és Scene_Class szerint rétegzett.
def make_folds(df, n_splits=5, seed=42):
    from sklearn.model_selection import StratifiedGroupKFold
    idx = np.where(df['Use'].to_numpy())[0]
    sub = df.iloc[idx]
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for tr, te in sgkf.split(idx, sub['Scene_Class'], groups=sub['Group']):
        folds.append((idx[tr], idx[te]))
    return folds


def inner_val_split(df, train_idx, frac=0.2, seed=0, protect_rare_zones=True):
    """
    A train foldon belül csoportonként leválaszt egy validációs részt (early stopping-hoz).

    protect_rare_zones: a D és FP zónához mindössze 1-1 felvétel van. Ha az a csoport a belső
    validációba kerül, az adott zónafej egyetlen pozitív példát sem lát tanítás közben. Ezért
    azokat a csoportokat, amelyek egy zóna összes pozitív ablakát tartalmazzák, a trainben tartjuk.
    """
    sub = df.iloc[train_idx]
    groups = np.array(sorted(sub['Group'].unique()), dtype=object)
    forced = set()
    if protect_rare_zones:
        for c in [c for c in df.columns if c.startswith('Live_')]:
            pos = sub[sub[c] == 1]['Group'].unique()
            if 0 < len(pos) <= 1:
                forced.update(pos)
    free = np.array([g for g in groups if g not in forced], dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(free)
    n_val = max(1, int(round(len(groups) * frac)))
    val_groups = set(free[:min(n_val, max(len(free) - 1, 0))])
    is_val = sub['Group'].isin(val_groups).to_numpy()
    return train_idx[~is_val], train_idx[is_val]


def describe_fold(df, idx, name):
    sub = df.iloc[idx]
    pos = {c[5:]: int(sub[c].sum()) for c in sub.columns if c.startswith('Live_')}
    return (f"{name}: {len(idx)} ablak, {sub['Group'].nunique()} jelenet "
            f"({dict(sub['Scene_Class'].value_counts())}), élő/zóna {pos}")


# Torch Dataset

# Augmentáció: fizikailag érvényes transzformációk.
# Amit nem csinálunk: azimut-tükrözés (bal/jobb ülések cseréje). Kézenfekvő lenne, mert
# megduplázná a D és FP zóna adatát, de a kabin nem szimmetrikus a radar tengelyére: a
# zónakalibráció szerint a tükrözött pozíciók 5-6 binnel mellémennek. Ferde beépítésnél ez
# hamis címkéket adna.
AUG_DEFAULTS = dict(
    time_reverse=0.5,      # időtükrözés valószínűsége (a légzés erre invariáns)
    gain_jitter_db=2.5,    # globális dB-eltolás ±; a napok/felállások közti szintingadozást utánozza
    range_shift=1,         # ±bin elcsúsztatás a range tengelyen (ülésállás, apró szenzorelmozdulás)
    az_shift=0,            # azimut eltolás – alapból 0, mert elmozdítja a jelet a zóna-ROI-ból
    noise_std=0.10,        # additív zaj normalizált egységben
    crop_frames=None,      # ha megadott (pl. 64), véletlen időbeli kivágás a 80 frame-ből
)


def augment(d, rng, cfg, time_keys, stats):
    """d: {kulcs: nyers (dB) tömb}. Helyben módosít és visszaad."""
    flip = rng.random() < cfg['time_reverse']
    gain = rng.uniform(-cfg['gain_jitter_db'], cfg['gain_jitter_db']) if cfg['gain_jitter_db'] else 0.0
    rsh = int(rng.integers(-cfg['range_shift'], cfg['range_shift'] + 1)) if cfg['range_shift'] else 0
    ash = int(rng.integers(-cfg['az_shift'], cfg['az_shift'] + 1)) if cfg['az_shift'] else 0
    t0 = None
    out = {}
    for k, x in d.items():
        if gain and k != 'resp_ratio':          # a resp_ratio arány, nem dB -> nem tolható
            x = x + gain
        if rsh:
            x = np.roll(x, rsh, axis=RANGE_AXIS.get(k, 0))
        if ash and x.ndim >= 2:
            x = np.roll(x, ash, axis=-1)        # az utolsó tengely az azimut minden kulcsnál
        if k in time_keys:
            if cfg['crop_frames'] and x.shape[0] > cfg['crop_frames']:
                if t0 is None:
                    t0 = int(rng.integers(0, x.shape[0] - cfg['crop_frames'] + 1))
                x = x[t0:t0 + cfg['crop_frames']]
            if flip:
                x = x[::-1]
        out[k] = np.ascontiguousarray(x, dtype=np.float32)
    return out


try:
    import torch
    from torch.utils.data import Dataset

    class CPDWindowDataset(Dataset):
        """
        Visszaad: inputs {kulcs: tensor}, targets {'present': (5,), 'object': (5,)}, index.
        A modellnek átadott kulcsok: input_keys (alapból 'spatial' és 'liveness', a régi
        CoreDualBranchCPD bemenete; a ZoneROICPD a 'spatial', 'resp_power' és 'resp_ratio' kulcsokat kapja).
        """
        def __init__(self, df, indices, npz_dir, stats, input_keys=('spatial', 'liveness'),
                     augment=False, aug_cfg=None, seed=0):
            self.df = df.iloc[indices].reset_index(drop=True)
            self.indices = np.asarray(indices)
            self.npz_dir = npz_dir
            self.stats = stats
            self.keys = list(input_keys)
            self.augment = augment
            self.aug_cfg = dict(AUG_DEFAULTS, **(aug_cfg or {}))
            self.seed = seed
            self.y = zone_targets(self.df)
            self.obj = zone_objects(self.df)

        def __len__(self):
            return len(self.df)

        def __getitem__(self, i):
            d = load_npz(os.path.join(self.npz_dir, self.df.at[i, 'Filename']), self.keys)
            if self.augment:
                # epochonként más: a worker-seed és az index együtt adja a véletlent
                rng = np.random.default_rng((self.seed, i, torch.initial_seed() % (2 ** 31)))
                d = augment(d, rng, self.aug_cfg, TIME_KEYS, self.stats)
            inputs = {}
            for k, x in d.items():
                x = normalize(x, k, self.stats)
                if self.augment and self.aug_cfg['noise_std']:
                    x = x + rng.normal(0, self.aug_cfg['noise_std'], x.shape).astype(np.float32)
                inputs[k] = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
            targets = {'present': torch.from_numpy(self.y[i].copy()),
                       'object': torch.from_numpy(self.obj[i].astype(np.float32))}
            return inputs, targets, int(self.indices[i])
except ImportError:   # torch nélkül is importálható (baseline, statisztikák)
    CPDWindowDataset = None