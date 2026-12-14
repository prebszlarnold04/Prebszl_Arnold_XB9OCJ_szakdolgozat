"""
exp_data.py - a kísérleti protokoll adatrétege (a datahandler.py-ra épül, azt nem módosítja).

  * protocol_folds   : a seed vezérli a fold-felosztást (azonos seed -> azonos fold minden ágon)
  * scenario_groups  : R2, a 2026_09 kampányban szcenárió-konfiguráció szerinti csoportosítás
  * build_fold_zone_map : R1, foldonkénti zónakalibráció csak a fold tanító felvételeiből
  * WindowDatasetExp : a CPDWindowDataset kiegészítése: a --crop-frames kiértékeléskor is érvényes
  * PointCloudDataset: az F ág adatbetöltője (pontfelhő + zónahozzárendelés + augmentáció)
"""
import os
import json
import hashlib
import numpy as np
import pandas as pd

from label_parser_zala import SEATS, zone_targets, zone_objects
import datahandler as dh

TIME_KEYS = getattr(dh, 'TIME_KEYS', {'spatial', 'spatial_el', 'spatial_static', 'liveness'})


# --- foldok és csoportok ---
R2_FIELDS = ['Behaviour', 'Outside', 'Window']


def scenario_groups(df, campaign='2026_09'):
    """R2: a megadott kampányban a csoport = üléskódok + viselkedés + külső mozgás + ablakállapot
    (a szcenárió-azonosító és a légzésszám nem része, így az ugyanazt a konfigurációt más
    légzésszámmal rögzítő felvételek egy csoportba kerülnek). A többi kampányban a felvétel marad.
    A korrigált címkéket (Seat_* oszlopok, LABEL_CORRECTIONS) használja, nem a fájlnevet."""
    g = df['Recording'].astype(str).copy()
    if 'Dataset' not in df.columns:
        raise ValueError('R2-höz a labels_windows.csv "Dataset" oszlopa kell (cpd_extract.py v3)')
    m = df['Dataset'].astype(str) == campaign
    seat = df.loc[m, [f'Seat_{s}' for s in SEATS]].astype(str).agg('_'.join, axis=1)
    extra = df.loc[m, [c for c in R2_FIELDS if c in df.columns]].astype(str).agg('_'.join, axis=1)
    g[m] = campaign + ':' + seat + '|' + extra
    return g


def protocol_folds(df, n_splits=5, seed=42, fold_seed_mode='seed', fixed_fold_seed=42,
                   use_scenario_groups=False):
    """A kísérleti protokoll foldjai. fold_seed_mode='seed': a fold-felosztás véletlenmagja maga a
    futás seedje. 'fixed': minden seed ugyanazt a fixed_fold_seed
    felosztást kapja (a train_cpd.py korábbi viselkedése). Visszaad: (folds, fold_seed, df)."""
    fold_seed = int(seed) if fold_seed_mode == 'seed' else int(fixed_fold_seed)
    if use_scenario_groups:
        df = df.copy()
        df['Group_Original'] = df['Group']
        df['Group'] = scenario_groups(df)
    folds = dh.make_folds(df, n_splits, fold_seed)
    return folds, fold_seed, df


def folds_hash(df, folds):
    h = hashlib.sha1()
    for tr, te in folds:
        h.update(','.join(sorted(df.iloc[te]['Filename'].astype(str))).encode())
        h.update(b'|')
    return h.hexdigest()[:12]


def file_md5(path, n=12):
    if not path or not os.path.exists(path):
        return None
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:n]


# --- R1: foldonkénti zónakalibráció ---
def build_fold_zone_map(df, train_idx, npz_dir, out_dir, **calib_kw):
    """A calibrate_zones.build_zone_map-et a fold tanító ablakaira szűkített táblán futtatja
    (a teszt fold felvételei sem az alapvonalba, sem a bizonyítékba nem kerülnek be).

    Tartalék: ha a fold tanítóhalmazában egy zónához nincs egyszemélyes felvétel (például mert
    az összes ilyen felvétel a teszt foldba került, R2 mellett ez gyakori), a zóna bizonyítékát
    azokból a tanító felvételekből képezzük, amelyekben a zóna élő foglalt (többszemélyes is).
    A győztes-választás a többi zóna bizonyítékával szemben dönt a közös cellákról. Ez sem
    használ teszt-adatot; az érintett zónák a visszatérési értékben és a naplóban szerepelnek.
    Visszaad: (zone_map.npz útja, tartalékkal kalibrált zónák listája)."""
    import contextlib
    import io
    import calibrate_zones as cz
    path = os.path.join(out_dir, 'zone_map.npz')
    fb_path = os.path.join(out_dir, 'fallback_zones.json')
    if os.path.exists(path):
        fb = json.load(open(fb_path)) if os.path.exists(fb_path) else []
        return path, fb
    sub = df.copy()
    keep = np.zeros(len(sub), bool)
    keep[np.asarray(train_idx)] = True
    sub['Use'] = sub['Use'].to_numpy() & keep
    fallback = []
    orig = cz.select_candidates

    def select_with_fallback(use, s):
        cand = orig(use, s)
        if len(cand) == 0:
            cand = use[(use[f'Live_{s}'] == 1) & (use['Label_Uncertain'] == 0)]['Recording'].unique()
            if len(cand):
                fallback.append(s)
                print(f'[R1 tartalék] {s}: nincs egyszemélyes tanító felvétel, {len(cand)} többszemélyes '
                      f'felvételből kalibrálva')
        return cand
    buf = io.StringIO()
    cz.select_candidates = select_with_fallback
    try:
        with contextlib.redirect_stdout(buf):
            os.makedirs(out_dir, exist_ok=True)
            cz.build_zone_map(sub, npz_dir, out_dir, **calib_kw)
    finally:
        cz.select_candidates = orig
    with open(os.path.join(out_dir, 'calibration_log.txt'), 'w') as f:
        f.write(buf.getvalue())
    save_json(fallback, fb_path)
    return path, fallback


def load_masks(path):
    d = np.load(path)
    masks = d['masks'].astype(np.float32)
    if 'seats' in d.files:
        seats = [str(s) for s in d['seats']]
        if seats != list(SEATS):
            raise ValueError(f'{path}: a zónatérkép ülés-sorrendje {seats}, a címkéké {SEATS}. '
                             f'Futtasd újra a calibrate_zones.py-t.')
    return masks


# --- ablak-adathalmaz: crop kiértékeléskor is ---
if dh.CPDWindowDataset is not None:
    import torch

    class WindowDatasetExp(dh.CPDWindowDataset):
        """Mint a CPDWindowDataset, de ha crop_frames meg van adva, a rövidebb ablakot
        kiértékeléskor is alkalmazza (középső T' frame), nem csak a tanító augmentációban.
        Tanításkor (augment=True) a datahandler.augment véletlen kivágása marad érvényben.
        Ugyanaz a kivágás minden időtengelyes kulcsra vonatkozik; a resp_power/resp_ratio
        ablakszintű térkép (nincs időtengelye), ezért változatlan (lásd EXPERIMENTS.md, E6)."""

        def __init__(self, *args, crop_frames=None, **kw):
            super().__init__(*args, **kw)
            self.crop_frames = int(crop_frames) if crop_frames else None

        def __getitem__(self, i):
            inputs, targets, idx = super().__getitem__(i)
            c = self.crop_frames
            if c:
                for k, x in inputs.items():
                    if k in TIME_KEYS and x.shape[0] > c:
                        t0 = (x.shape[0] - c) // 2
                        inputs[k] = x[t0:t0 + c].contiguous()
            return inputs, targets, idx
else:
    WindowDatasetExp = None


# --- pontfelhő ---
PC_AUG_DEFAULTS = dict(
    point_dropout=0.10,       # pontonkénti elhagyás valószínűsége
    jitter=(0.02, 1.0, 1.0, 0.5, 0.02),   # Gauss-szórás: m, fok, fok, dB, arány
    range_shift=1,            # +-bin az összes ponton (mint a D range_shift augmentációja)
    gain_jitter_db=2.5,       # globális dB-eltolás, mint a D-ben
)


def pointcloud_rows(store, df, indices):
    rows = []
    miss = []
    for i in indices:
        f = df.iloc[i]['Filename']
        j = store['index'].get(str(f))
        if j is None:
            miss.append(f)
        rows.append(-1 if j is None else j)
    if miss:
        raise KeyError(f'{len(miss)} ablak hiányzik a pontfelhő-fájlból (pl. {miss[:3]}); '
                       f'futtasd újra az extract_pointcloud.py-t')
    return np.asarray(rows)


def pointcloud_feat_stats(store, df, train_idx):
    rows = pointcloud_rows(store, df, train_idx)
    v = store['valid'][rows]
    p = store['pts'][rows][v]
    if len(p) < 2:
        return {'mean': [0.0] * 5, 'std': [1.0] * 5}
    return {'mean': p.mean(0).astype(float).tolist(), 'std': np.maximum(p.std(0), 1e-3).astype(float).tolist()}


try:
    import torch
    from torch.utils.data import Dataset

    class PointCloudDataset(Dataset):
        def __init__(self, df, indices, store, masks, feat_stats, augment=False, aug_cfg=None, seed=0):
            from extract_pointcloud import zone_of_points
            self._zone_of_points = zone_of_points
            self.df = df.iloc[indices].reset_index(drop=True)
            self.indices = np.asarray(indices)
            self.rows = pointcloud_rows(store, df, indices)
            self.pts = store['pts'][self.rows]
            self.idx = store['idx'][self.rows].astype(np.int64)
            self.valid = store['valid'][self.rows]
            self.range_res = float(store['params']['range_res'])
            self.masks = masks
            self.R = masks.shape[1]
            self.mean = np.asarray(feat_stats['mean'], np.float32)
            self.std = np.asarray(feat_stats['std'], np.float32)
            self.augment = augment
            self.aug = dict(PC_AUG_DEFAULTS, **(aug_cfg or {}))
            self.seed = seed
            self.y = zone_targets(self.df)
            self.obj = zone_objects(self.df)

        def __len__(self):
            return len(self.df)

        def __getitem__(self, i):
            p = self.pts[i].copy()
            ix = self.idx[i].copy()
            v = self.valid[i].copy()
            if self.augment:
                rng = np.random.default_rng((self.seed, i, torch.initial_seed() % (2 ** 31)))
                a = self.aug
                if a['range_shift']:
                    s = int(rng.integers(-a['range_shift'], a['range_shift'] + 1))
                    if s:
                        ix[:, 0] += s
                        p[:, 0] += s * self.range_res
                        v &= (ix[:, 0] >= 0) & (ix[:, 0] < self.R)
                if a['gain_jitter_db']:
                    p[:, 3] += rng.uniform(-a['gain_jitter_db'], a['gain_jitter_db'])
                if a['point_dropout']:
                    v &= rng.random(len(v)) >= a['point_dropout']
                if a['jitter'] is not None:
                    p += rng.normal(0, 1, p.shape).astype(np.float32) * np.asarray(a['jitter'], np.float32)
                    p[:, 4] = np.clip(p[:, 4], 0, 1)
            zone = self._zone_of_points(ix, v, self.masks)
            feat = (p - self.mean) / self.std
            feat[~v] = 0.0
            inputs = {'pc_feat': torch.from_numpy(feat.astype(np.float32)),
                      'pc_valid': torch.from_numpy(v.astype(np.float32)),
                      'pc_zone': torch.from_numpy(zone)}
            targets = {'present': torch.from_numpy(self.y[i]),
                       'object': torch.from_numpy(self.obj[i].astype(np.float32))}
            return inputs, targets, int(self.indices[i])

    def dense_aug_draws(seed, i, aug_cfg):
        """A datahandler.augment első három véletlen húzásának (időtükrözés, erősítés, range-eltolás)
        pontos megismétlése ugyanazzal a véletlenmaggal, amellyel a CPDWindowDataset dolgozik.
        Így a H1 pontfelhője ugyanazt a range-eltolást és dB-erősítést kapja, mint a sűrű térkép
        ugyanabban a mintában (tests/test_hybrid.py ellenőrzi)."""
        rng = np.random.default_rng((seed, i, torch.initial_seed() % (2 ** 31)))
        rng.random()                                               # időtükrözés (a pontokra nem hat)
        g = aug_cfg['gain_jitter_db']
        gain = rng.uniform(-g, g) if g else 0.0
        rs = aug_cfg['range_shift']
        rsh = int(rng.integers(-rs, rs + 1)) if rs else 0
        return float(gain), rsh

    class HybridDataset(Dataset):
        """H1 adatbetöltő: a sűrű bemenet (WindowDatasetExp, a D-vel azonos normalizálás és
        augmentáció) és a pontfelhő (a PointCloudDataset tárolt pontjai) egy mintában.
        Augmentációnál a range-eltolás és az erősítés a sűrű ág húzásából jön (dense_aug_draws),
        a pontelhagyás és a jitter a pontfelhő saját, független véletlenjéből (PC_AUG_DEFAULTS)."""

        def __init__(self, df, indices, npz_dir, stats, dense_keys, store, masks, feat_stats,
                     augment=False, aug_cfg=None, pc_aug_cfg=None, seed=0, crop_frames=None):
            self.dense = WindowDatasetExp(df, indices, npz_dir, stats, list(dense_keys), augment=augment,
                                          aug_cfg=aug_cfg, seed=seed, crop_frames=crop_frames)
            self.pc = PointCloudDataset(df, indices, store, masks, feat_stats, augment=False,
                                        aug_cfg=pc_aug_cfg, seed=seed)
            self.augment = augment
            self.seed = seed

        def __len__(self):
            return len(self.dense)

        def __getitem__(self, i):
            inputs, targets, idx = self.dense[i]
            pc = self.pc
            p = pc.pts[i].copy()
            ix = pc.idx[i].copy()
            v = pc.valid[i].copy()
            if self.augment:
                gain, rsh = dense_aug_draws(self.seed, i, self.dense.aug_cfg)
                if rsh:
                    ix[:, 0] += rsh
                    p[:, 0] += rsh * pc.range_res
                    v &= (ix[:, 0] >= 0) & (ix[:, 0] < pc.R)
                if gain and self.dense.aug_cfg.get('gain_jitter_db'):
                    p[:, 3] += gain
                rng = np.random.default_rng((self.seed, i, torch.initial_seed() % (2 ** 31), 1))
                a = pc.aug
                if a['point_dropout']:
                    v &= rng.random(len(v)) >= a['point_dropout']
                if a['jitter'] is not None:
                    p += rng.normal(0, 1, p.shape).astype(np.float32) * np.asarray(a['jitter'], np.float32)
                    p[:, 4] = np.clip(p[:, 4], 0, 1)
            zone = pc._zone_of_points(ix, v, pc.masks)
            feat = (p - pc.mean) / pc.std
            feat[~v] = 0.0
            inputs['pc_feat'] = torch.from_numpy(feat.astype(np.float32))
            inputs['pc_valid'] = torch.from_numpy(v.astype(np.float32))
            inputs['pc_zone'] = torch.from_numpy(zone)
            return inputs, targets, idx
except ImportError:
    PointCloudDataset = None
    HybridDataset = None


def save_json(obj, path):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1, default=str)
