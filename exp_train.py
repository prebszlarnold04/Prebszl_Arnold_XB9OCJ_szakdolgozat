"""
exp_train.py - egy kísérleti ág egy seedjének futtatása az egységes protokollon.

Az egységes protokoll (minden ágra azonos):
  * 5-fold StratifiedGroupKFold (datahandler.make_folds), a fold-felosztás véletlenmagja a
    futás seedje (--fold-seed-mode seed, alapértelmezés). Azonos seed -> azonos fold minden ágon.
  * a seed vezérli a belső validációs leválasztást (seed + k), az inicializálást és az
    augmentációt (foldonként torch.manual_seed(seed + 1000 k), így megszakítás után a folytatott
    fold ugyanazt adja, mint megszakítás nélkül)
  * azonos metrikák (train_cpd.zone_report + jelenetszintű metrikák), azonos kimeneti formátum:
      oof_predictions.csv  Filename, Recording, Group, Fold, Scene_Class, Live_*, Seat_*, p_<zóna>, p_scene
      summary.json         status, a teljes feloldott konfiguráció, paraméterszám, metrikák
      fold_assignment.csv, zone_report.csv, recording_report.csv, history_fold{k}.csv, ...
  * a train_cpd.py tanítási ciklusa (zónakiegyensúlyozás, kemény negatív súlyozás oszloponkénti
    visszaskálázással, maszkolt validációs veszteség, early stopping, ReduceLROnPlateau)
    változtatás nélkül itt is érvényes; a CFG alapértékeit a train_cpd.CFG-ből veszi.

Egyedi futtatás (a run_experiments.py ezt hívja ágonként és seedenként):
  python exp_train.py --arm D --seed 42 --npz-dir "<...>" --out-root runs/exp
  python exp_train.py --arm C --seed 43 ...
  python exp_train.py --arm D --seed 42 --roi-mode pool          # tetszőleges kapcsoló-kombináció
  python exp_train.py --arm D --seed 42 --smoke                  # 1 fold, 1 epoch
"""
import os
import sys
import copy
import json
import time
import shutil
import hashlib
import argparse
import platform
import numpy as np
import pandas as pd

import train_cpd as tc
from label_parser_zala import SEATS, LIVE_COLS, load_window_labels, zone_targets, zone_objects
import datahandler as dh
import exp_data as ed
import exp_metrics as em
from exp_arms import get_arm, ALIASES

VOLATILE_KEYS = {'num_workers', 'use_wandb', 'wandb_entity', 'wandb_project', 'wandb_run', 'out_dir',
                 'device', 'resume'}


# --- konfiguráció feloldása ---
def resolve_cfg(arm_id, seed, npz_dir, out_root, epochs=None, smoke=False, fold_seed_mode='seed',
                fixed_fold_seed=42, r1=False, r2=False, zone_map=None, pointcloud=None,
                num_workers=None, batch_size=None, use_wandb=False, overrides=None, labels_csv=None):
    spec = get_arm(arm_id)
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    cfg = copy.deepcopy(tc.CFG)
    cfg.update(npz_dir=npz_dir, use_wandb=use_wandb, wandb_run=None, tune_threshold=False)
    if labels_csv:
        cfg['csv'] = labels_csv
    if epochs is not None:
        cfg['epochs'] = int(epochs)
    if smoke:
        cfg['epochs'] = 1
    if num_workers is not None:
        cfg['num_workers'] = int(num_workers)
    if batch_size is not None:
        cfg['batch_size'] = int(batch_size)
    cfg['seed'] = int(seed)
    cfg['fold_seed_mode'] = fold_seed_mode
    cfg['fold_seed'] = int(seed) if fold_seed_mode == 'seed' else int(fixed_fold_seed)
    cfg['n_folds_run'] = 1 if smoke else cfg['n_splits']
    cfg['smoke'] = bool(smoke)

    kind = spec['kind']
    mk = dict(spec['model_kwargs'])
    # egyedi kapcsolók (CLI) a kiválasztott ág fölé
    for k in ('roi_mode', 'cross_attn_bias', 'use_self_attention', 'temporal', 'pos_encoding'):
        if k in overrides:
            mk[k] = overrides[k]
    if 'temporal' in overrides or 'input_keys' in overrides:
        if kind == 'zone':
            kind = 'zone_exp'
    input_keys = list(overrides.get('input_keys', spec['input_keys']))
    if kind == 'zone_exp':
        mk['input_keys'] = input_keys
    cfg['model'] = kind
    cfg['model_kwargs'] = mk
    cfg['input_keys'] = input_keys
    if spec['hard_neg_neighbor_weight'] is not None:
        cfg['hard_neg_neighbor_weight'] = float(spec['hard_neg_neighbor_weight'])
        cfg['hard_neg_object_weight'] = float(spec['hard_neg_object_weight'])
    if overrides.get('no_hard_neg'):
        cfg['hard_neg_neighbor_weight'] = cfg['hard_neg_object_weight'] = 1.0
    crop = overrides.get('crop_frames', spec['crop_frames'])
    cfg['crop_frames'] = int(crop) if crop else None
    cfg['aug'] = dict(cfg['aug'], crop_frames=cfg['crop_frames'])
    cfg['per_fold_zones'] = bool(r1)
    cfg['scenario_groups'] = bool(r2)
    cfg['zone_map'] = zone_map or os.path.join(npz_dir, 'zone_map.npz')
    cfg['zone_map_md5'] = ed.file_md5(cfg['zone_map'])
    if kind in ('pointcloud', 'hybrid'):
        cfg['pointcloud'] = pointcloud or os.path.join(npz_dir, 'pointcloud_k64.npz')
        cfg['pointcloud_md5'] = ed.file_md5(cfg['pointcloud'])
        cfg['pc_aug'] = dict(ed.PC_AUG_DEFAULTS)
    custom = bool(overrides)
    cfg['arm'] = arm_id + ('+custom' if custom else '')
    cfg['arm_spec'] = spec
    cfg['overrides'] = overrides
    tag = ('_R1' if r1 else '') + ('_R2' if r2 else '')
    cfg['out_dir'] = os.path.join(out_root, cfg['arm'] + tag, str(seed))
    return cfg


def cfg_hash(cfg):
    stable = {k: v for k, v in cfg.items() if k not in VOLATILE_KEYS}
    return hashlib.sha1(json.dumps(stable, sort_keys=True, default=str).encode()).hexdigest()[:12]


def versions():
    v = {'python': platform.python_version(), 'platform': platform.platform(),
         'numpy': np.__version__, 'pandas': pd.__version__}
    try:
        import torch
        v['torch'] = torch.__version__
        v['cuda'] = torch.version.cuda if torch.cuda.is_available() else None
    except ImportError:
        pass
    try:
        import sklearn
        v['sklearn'] = sklearn.__version__
    except ImportError:
        pass
    return v


# --- modell ---
def build_model(cfg, masks_path=None, n_zones=5):
    kind = cfg['model']
    mk = dict(cfg['model_kwargs'])
    zm = masks_path or cfg['zone_map']
    if kind == 'zone':
        import cpd_model_zone
        return cpd_model_zone.build(zm, n_zones=n_zones, **mk)
    if kind == 'zone_exp':
        import cpd_model_zone_exp
        return cpd_model_zone_exp.build(zm, n_zones=n_zones, **mk)
    if kind == 'legacy':
        from cpd_model import CoreDualBranchCPD
        return CoreDualBranchCPD(n_zones=n_zones)
    if kind == 'pointcloud':
        import cpd_model_pointcloud
        return cpd_model_pointcloud.build(n_zones=n_zones, **mk)
    if kind == 'hybrid':
        import cpd_model_hybrid
        return cpd_model_hybrid.build(zm, n_zones=n_zones, **mk)
    raise ValueError(f'ismeretlen modelltípus: {kind}')


def count_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def example_inputs(cfg, masks, batch=1):
    import torch
    Z, R, EL, AZ = masks.shape
    T = cfg['crop_frames'] or 80
    pc = None
    if cfg['model'] in ('pointcloud', 'hybrid'):
        K = 64
        g = torch.Generator().manual_seed(0)
        pc = {'pc_feat': torch.randn(batch, K, 5, generator=g),
              'pc_valid': (torch.rand(batch, K, generator=g) > 0.3).float(),
              'pc_zone': torch.randint(-1, Z, (batch, K), generator=g)}
        if cfg['model'] == 'pointcloud':
            return pc
    shapes = {'spatial': (T, R, AZ), 'liveness': (80, R), 'resp_power': (R, EL, AZ),
              'resp_ratio': (R, EL, AZ), 'spatial_el': (T, R, EL), 'spatial_static': (T, R, AZ)}
    x = {k: torch.randn((batch,) + shapes[k]) for k in dense_keys(cfg)}
    if pc is not None:
        x.update(pc)
    return x


def dense_keys(cfg):
    """A sűrű (npz-ből olvasott) bemeneti kulcsok; a H1-nél a pontfelhő-kulcsok nélkül."""
    return [k for k in cfg['input_keys'] if not k.startswith('pc_')]


def logits_of(model, inputs):
    import torch
    out = model(inputs)
    if isinstance(out, (list, tuple)):
        out = torch.cat([o.reshape(o.shape[0], -1) for o in out], dim=1)
    return out


def count_flops(model, x):
    """FLOPs egy forward-ra (1 szorzás-összeadás = 2 FLOP).
    Két buktató van: (1) eval módban a PyTorch MultiheadAttention / Transformer "fast path"
    fuzionált kernelt hív, amit a FlopCounterMode nem számol -> a számlálás train módban
    (no_grad mellett) fut, ami a műveletek számát nem változtatja; (2) az nn.LSTM CPU-s
    kernelét a FlopCounterMode egyáltalán nem látja -> az LSTM-eket analitikusan adjuk hozzá:
    2 * irányok * T * B * 4 * H * (I + H)."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    lstm_flops = [0]

    def hook(m, inp, out):
        xin = inp[0]
        B, T, I = (xin.shape if m.batch_first else (xin.shape[1], xin.shape[0], xin.shape[2]))
        H = m.hidden_size
        dirs = 2 if m.bidirectional else 1
        f, i_ = 0, I
        for _ in range(m.num_layers):
            f += 2 * dirs * T * B * 4 * H * (i_ + H)
            i_ = H * dirs
        lstm_flops[0] += f
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, torch.nn.LSTM)]
    was = model.training
    model.train(True)
    try:
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            logits_of(model, x)
    finally:
        model.train(was)
        for h in hs:
            h.remove()
    return float(fc.get_total_flops() + lstm_flops[0]), float(lstm_flops[0])


def measure_cfar_ms(cfg, store, n_windows=12, n_rep=3):
    """A pontfelhő-ág kinyerési költsége: az extract_window (CA-CFAR minden elevációra, K legerősebb
    pont kiválasztása, jellemzők) ideje egy ablakra, ms. Az ablakok a pontfelhő-fájl ablakaiból
    egyenletesen kiválasztott valódi térképek, a fájlbeolvasás nincs benne (üzemben a térkép már
    a memóriában van). Az idő a hálózat inferenciaidejéhez adandó, hogy az F ág összköltsége
    összevethető legyen a sűrű ágakéval. A sűrű térképek előállítása (nyalábformálás, légzéssáv)
    a sűrű és a ritka ágnál közös, ezért egyiknél sem szerepel."""
    from extract_pointcloud import extract_window
    params = dict(store['params'])
    names = [str(f) for f in store['filenames']]
    step = max(1, len(names) // n_windows)
    wins = []
    for f in names[::step]:
        pth = os.path.join(cfg['npz_dir'], f)
        if os.path.exists(pth):
            with np.load(pth) as d:
                wins.append((d['resp_power'].astype(np.float32), d['resp_ratio'].astype(np.float32)))
        if len(wins) >= n_windows:
            break
    if not wins:
        return {}
    for w in wins[:2]:                                            # bemelegítés
        extract_window(w[0], w[1], params)
    ts = []
    for w in wins:
        for _ in range(n_rep):
            t0 = time.perf_counter()
            extract_window(w[0], w[1], params)
            ts.append((time.perf_counter() - t0) * 1e3)
    return {'cfar_ms_median': float(np.median(ts)), 'cfar_ms_p90': float(np.percentile(ts, 90)),
            'cfar_windows': len(wins)}


def measure_resources(cfg, n_runs=20, threads=1, store=None):
    """Paraméterszám, FLOPs (torch.utils.flop_counter, 1 ablak), CPU inferenciaidő (batch=1,
    `threads` szál, 3 bemelegítés után 20 mérés mediánja, ms), bemeneti adatméret (bájt)."""
    import torch
    masks = ed.load_masks(cfg['zone_map'])
    res = {'input_keys': '+'.join(cfg['input_keys'])}
    if cfg['model'] == 'baseline':
        shapes = {'spatial': 80 * masks.shape[1] * masks.shape[3], 'liveness': 80 * masks.shape[1],
                  'resp_power': int(np.prod(masks.shape[1:])), 'resp_ratio': int(np.prod(masks.shape[1:])),
                  'spatial_static': 80 * masks.shape[1] * masks.shape[3]}
        res.update(params=7, flops=float('nan'), cpu_ms_median=float('nan'),
                   input_bytes=int(4 * sum(shapes[k] for k in cfg['input_keys'])),
                   note='6 kézi jellemző + bias; a jellemzőszámítás költsége nincs benne')
        return res
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    x = example_inputs(cfg, masks)
    res['params'] = count_params(model)
    try:
        res['flops'], res['flops_lstm'] = count_flops(model, x)
    except Exception as e:                                       # pragma: no cover
        res['flops'] = float('nan')
        res['flops_error'] = str(e)
    old = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        with torch.no_grad():
            for _ in range(3):
                logits_of(model, x)
            ts = []
            for _ in range(n_runs):
                t0 = time.perf_counter()
                logits_of(model, x)
                ts.append((time.perf_counter() - t0) * 1e3)
    finally:
        torch.set_num_threads(old)
    res['cpu_ms_median'] = float(np.median(ts))
    res['cpu_threads'] = threads
    res['cpu_runs'] = n_runs
    if cfg['model'] in ('pointcloud', 'hybrid'):
        dense_b = int(sum(v.numel() * 4 for k, v in x.items() if not k.startswith('pc_')))
        res['input_bytes'] = dense_b + int(64 * 5 * 4)
        if store is not None:
            npts = float(store['valid'].sum(1).mean())
            res['avg_points_per_window'] = npts
            res['input_bytes_effective'] = dense_b + int(round(npts * 5 * 4))
            res.update(measure_cfar_ms(cfg, store))
            if 'cfar_ms_median' in res:
                res['total_ms_median'] = res['cpu_ms_median'] + res['cfar_ms_median']
    else:
        res['input_bytes'] = int(sum(v.numel() * 4 for v in x.values()))
    return res


# --- A ág: jelenetszintű fizikai baseline (seedenként, ugyanazon foldokon) ---
def run_baseline_exp(df, folds, cfg, feature_cache=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    out_dir = cfg['out_dir']
    os.makedirs(out_dir, exist_ok=True)
    use = np.where(df['Use'])[0]
    feats = None
    if feature_cache and os.path.exists(feature_cache):
        fc = pd.read_csv(feature_cache).set_index('Filename')
        if set(df.iloc[use]['Filename']) <= set(fc.index):
            feats = fc.loc[df.iloc[use]['Filename']].set_index(pd.Index(use))
    if feats is None:
        feats = pd.DataFrame([tc.physics_features(os.path.join(cfg['npz_dir'], df.at[i, 'Filename']))
                              for i in use], index=use)
        if feature_cache:
            os.makedirs(os.path.dirname(feature_cache) or '.', exist_ok=True)
            feats.assign(Filename=df.iloc[use]['Filename'].to_numpy()).to_csv(feature_cache, index=False)
    y = zone_targets(df).max(1)
    oof = np.full(len(df), np.nan)
    fold_col = np.full(len(df), -1)
    for k, (tr, te) in enumerate(folds[:cfg['n_folds_run']]):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight='balanced', max_iter=1000))
        clf.fit(feats.loc[tr], y[tr])
        oof[te] = clf.predict_proba(feats.loc[te])[:, 1]
        fold_col[te] = k
    done = ~np.isnan(oof)
    pred = oof_frame(df, done, None, oof, fold_col)
    _, scene = em.all_metrics(pred, cfg['threshold'], SEATS, scene_only=True)
    single = {}
    for c in feats.columns:
        a = em._auroc(y[use] > 0, feats[c].to_numpy())
        single[c] = max(a, 1 - a)
    pred.to_csv(os.path.join(out_dir, 'oof_predictions.csv'), index=False)
    return scene, {'feature_auroc_unsigned': single}


# --- DL ágak ---
def oof_frame(df, done, probs, p_scene, fold_col):
    cols = [c for c in ['Filename', 'Recording', 'Group', 'Dataset', 'Scene_Class'] if c in df.columns]
    seat_cols = [f'Seat_{s}' for s in SEATS if f'Seat_{s}' in df.columns]
    pred = df[done][cols + LIVE_COLS + seat_cols].copy()
    pred.insert(cols.index('Group') + 1 if 'Group' in cols else 2, 'Fold', fold_col[done])
    for i, s in enumerate(SEATS):
        pred[f'p_{s}'] = probs[done, i] if probs is not None else np.nan
    pred['p_scene'] = p_scene[done]
    return pred


def compute_weights(df, tr, cfg):
    """A train_cpd.run_cv súlyozása változtatás nélkül (zónakiegyensúlyozás + kemény negatív)."""
    y_tr = zone_targets(df.iloc[tr])
    pos = y_tr.sum(0)
    W = np.zeros_like(y_tr)
    for i in range(len(SEATS)):
        p_, n_ = y_tr[:, i].sum(), (1 - y_tr[:, i]).sum()
        if p_ > 0:
            W[y_tr[:, i] == 1, i] = 0.5 / p_
        if n_ > 0:
            W[y_tr[:, i] == 0, i] = 0.5 / n_
    if not cfg['zone_balance']:
        W = W * (y_tr.shape[0] * np.ones_like(pos))[None, :] * (pos / max(pos.sum(), 1))[None, :]
    act = np.array([1.0 if pos[i] > 0 else cfg['untrained_zone_weight'] for i in range(len(SEATS))])
    W = W * act[None, :]
    obj_tr = zone_objects(df.iloc[tr])
    counts = {}
    for i, s in enumerate(SEATS):
        neg = y_tr[:, i] == 0
        nb_idx = [SEATS.index(n) for n in tc.NEIGHBORS.get(s, []) if n in SEATS]
        nb_occ = y_tr[:, nb_idx].sum(1) > 0 if nb_idx else np.zeros(len(y_tr), bool)
        is_obj = obj_tr[:, i]
        mult = np.ones(len(y_tr))
        mult[neg & nb_occ] *= cfg['hard_neg_neighbor_weight']
        mult[neg & is_obj] *= cfg['hard_neg_object_weight']
        before = W[:, i].sum()
        W[:, i] *= mult
        after = W[:, i].sum()
        if after > 0:
            W[:, i] *= before / after
        counts[s] = int((neg & (nb_occ | is_obj)).sum())
    W = W / W.mean()
    return W, pos, counts


def _thr_arg(thr):
    """A train_cpd.zone_report egyes változatai a küszöböt csak skalárként kezelik a jelenet-szintű
    számításban (scene_acc), másoké tömböt is elfogad. A kísérleti protokollban a küszöb minden
    zónán és ablakon azonos (cfg['threshold']), ezért ilyenkor skalárt adunk át: ez mindkét
    változaton ugyanazt az eredményt adja."""
    t = np.asarray(thr, dtype=float)
    return float(t.flat[0]) if t.size and np.all(t == t.flat[0]) else thr


def run_cv_exp(df, folds, cfg, resume=True):
    import torch
    from torch.utils.data import DataLoader

    device = torch.device(cfg.get('device') or ('cuda' if torch.cuda.is_available() else 'cpu'))
    out_dir = cfg['out_dir']
    os.makedirs(out_dir, exist_ok=True)
    is_pc = cfg['model'] == 'pointcloud'
    is_hybrid = cfg['model'] == 'hybrid'
    store = None
    if is_pc or is_hybrid:
        from extract_pointcloud import load_store, info_loss
        if not os.path.exists(cfg['pointcloud']):
            raise SystemExit(f"Hiányzik a pontfelhő: {cfg['pointcloud']} -> futtasd az extract_pointcloud.py-t")
        store = load_store(cfg['pointcloud'])

    oof = np.full((len(df), len(SEATS)), np.nan, np.float32)
    oof_trainable = np.zeros((len(df), len(SEATS)), bool)
    oof_thr = np.full((len(df), len(SEATS)), cfg['threshold'], np.float32)
    fold_col = np.full(len(df), -1)
    info_rows, n_params, fold_meta = [], None, []
    bce = torch.nn.BCEWithLogitsLoss(reduction='none')

    def run_epoch(model, loader, loss_fn, opt=None, sel=None):
        train = opt is not None
        model.train(train)
        tot, n, probs, idxs = 0.0, 0, [], []
        with torch.set_grad_enabled(train):
            for inputs, targets, idx in loader:
                inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
                y = targets['present'].to(device)
                logits = logits_of(model, inputs)
                if sel is not None:
                    loss = (bce(logits, y) * sel).sum() / (sel.sum() * len(y))
                else:
                    loss = loss_fn(logits, y, idx) if train else loss_fn(logits, y)
                if train:
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                tot += loss.item() * len(y)
                n += len(y)
                probs.append(torch.sigmoid(logits).detach().cpu().numpy())
                idxs.append(idx.numpy())
        return tot / max(n, 1), np.concatenate(probs), np.concatenate(idxs)

    for k, (tr_all, te) in enumerate(folds[:cfg['n_folds_run']]):
        fold_file = os.path.join(out_dir, f'fold{k}.npz')
        if resume and os.path.exists(fold_file):
            d = np.load(fold_file)
            oof[d['te']] = d['p_te']
            oof_thr[d['te']] = d['thr']
            oof_trainable[d['te']] = d['trainable'][None, :]
            fold_col[d['te']] = k
            n_params = int(d['n_params'])
            fold_meta.append(json.loads(str(d['meta'])))
            if is_pc and os.path.exists(os.path.join(out_dir, f'info_loss_fold{k}.csv')):
                info_rows.append(pd.read_csv(os.path.join(out_dir, f'info_loss_fold{k}.csv')))
            print(f'===== FOLD {k + 1}: kész (folytatás), kihagyva')
            continue

        fseed = cfg['seed'] + 1000 * k
        torch.manual_seed(fseed)
        np.random.seed(fseed % (2 ** 32))
        tr, va = dh.inner_val_split(df, tr_all, frac=0.2, seed=cfg['seed'] + k)
        print(f"\n===== {cfg['arm']} | seed {cfg['seed']} | FOLD {k + 1}/{len(folds)} =====")
        for idx_, name in [(tr, 'train'), (va, 'val'), (te, 'test')]:
            print('  ' + dh.describe_fold(df, idx_, name))

        # --- zónatérkép: globális vagy (R1) a fold tanító felvételeiből
        zm = cfg['zone_map']
        zone_fallback = []
        if cfg['per_fold_zones']:
            zm, zone_fallback = ed.build_fold_zone_map(df, tr_all, cfg['npz_dir'],
                                                       os.path.join(out_dir, f'zone_map_fold{k}'))
            print(f'  [R1] foldonkénti zónatérkép: {zm}'
                  + (f' | [!] egyszemélyes felvétel nélküli zónák (többszemélyes tartalék): {zone_fallback}'
                     if zone_fallback else ''))
        masks = ed.load_masks(zm) if cfg['model'] != 'legacy' or os.path.exists(zm) else None

        # --- adatbetöltők
        g = torch.Generator()
        g.manual_seed(fseed)
        if is_pc:
            fstats = ed.pointcloud_feat_stats(store, df, tr)
            ed.save_json(fstats, os.path.join(out_dir, f'pc_feat_stats_fold{k}.json'))
            mk = lambda idx_, aug, sh: DataLoader(
                ed.PointCloudDataset(df, idx_, store, masks, fstats, augment=aug, seed=fseed),
                batch_size=cfg['batch_size'], shuffle=sh, num_workers=cfg['num_workers'], generator=g)
            il = info_loss(df.iloc[te].reset_index(drop=True), store['idx'][ed.pointcloud_rows(store, df, te)],
                           store['valid'][ed.pointcloud_rows(store, df, te)], masks, SEATS)
            il.insert(0, 'fold', k)
            il.to_csv(os.path.join(out_dir, f'info_loss_fold{k}.csv'), index=False)
            info_rows.append(il)
        elif is_hybrid:
            stats = dh.compute_norm_stats(df.iloc[tr]['Filename'], cfg['npz_dir'], dense_keys(cfg))
            dh.save_stats(stats, os.path.join(out_dir, f'norm_stats_fold{k}.json'))
            fstats = ed.pointcloud_feat_stats(store, df, tr)
            ed.save_json(fstats, os.path.join(out_dir, f'pc_feat_stats_fold{k}.json'))
            mk = lambda idx_, aug, sh: DataLoader(
                ed.HybridDataset(df, idx_, cfg['npz_dir'], stats, dense_keys(cfg), store, masks, fstats,
                                 augment=aug, aug_cfg=cfg['aug'], pc_aug_cfg=cfg.get('pc_aug'), seed=fseed,
                                 crop_frames=cfg['crop_frames']),
                batch_size=cfg['batch_size'], shuffle=sh, num_workers=cfg['num_workers'],
                pin_memory=device.type == 'cuda', generator=g)
        else:
            stats = dh.compute_norm_stats(df.iloc[tr]['Filename'], cfg['npz_dir'], cfg['input_keys'])
            dh.save_stats(stats, os.path.join(out_dir, f'norm_stats_fold{k}.json'))
            mk = lambda idx_, aug, sh: DataLoader(
                ed.WindowDatasetExp(df, idx_, cfg['npz_dir'], stats, cfg['input_keys'], augment=aug,
                                    aug_cfg=cfg['aug'], seed=fseed, crop_frames=cfg['crop_frames']),
                batch_size=cfg['batch_size'], shuffle=sh, num_workers=cfg['num_workers'],
                pin_memory=device.type == 'cuda', generator=g)
        dl_tr, dl_va, dl_te = mk(tr, cfg['augment'], True), mk(va, False, False), mk(te, False, False)

        W, pos, hn_counts = compute_weights(df, tr, cfg)
        trainable = {s: bool(pos[i] > 0) for i, s in enumerate(SEATS)}
        print(f'  kemény negatív ablakok: {hn_counts} | szorzók: szomszéd x{cfg["hard_neg_neighbor_weight"]:g}, '
              f'tárgy x{cfg["hard_neg_object_weight"]:g}')
        w_lookup = torch.tensor(W, dtype=torch.float32, device=device)
        row_of = {int(gi): r for r, gi in enumerate(tr)}
        y_va = zone_targets(df.iloc[va])
        sel = torch.tensor((y_va.sum(0) > 0).astype(np.float32), device=device)
        if sel.sum() == 0:
            sel = torch.ones(len(SEATS), device=device)

        def loss_fn(logits, y, idx=None):
            if idx is None:
                return bce(logits, y).mean()
            rows = torch.tensor([row_of[int(gi)] for gi in idx], device=device)
            return (bce(logits, y) * w_lookup[rows]).mean()

        model = build_model(cfg, zm).to(device)
        n_params = count_params(model)
        print(f"  modell: {cfg['model']} {cfg['model_kwargs']} | bemenet: {'+'.join(cfg['input_keys'])}"
              f"{' | crop ' + str(cfg['crop_frames']) if cfg['crop_frames'] else ''} | paraméter: {n_params:,}")
        opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
        best, best_state, wait, hist = float('inf'), None, 0, []
        t0 = time.time()
        for ep in range(cfg['epochs']):
            l_tr, _, _ = run_epoch(model, dl_tr, loss_fn, opt)
            l_va, p_va, i_va = run_epoch(model, dl_va, loss_fn, sel=sel)
            sched.step(l_va)
            _, sc_va = tc.zone_report(df.iloc[i_va], p_va, cfg['threshold'], trainable)
            hist.append({'epoch': ep, 'train_loss': l_tr, 'val_loss_selected_zones': l_va,
                         'lr': opt.param_groups[0]['lr'], 'sec': time.time() - t0, **sc_va})
            print(f"  ep {ep:02d} | train {l_tr:.4f} | val* {l_va:.4f} | val loc "
                  f"{sc_va.get('localization_balanced', float('nan')):.2f} | val scene-AUROC "
                  f"{sc_va.get('scene_auroc_living_vs_not', float('nan')):.3f}")
            if l_va < best - 1e-4 or best_state is None:
                best, best_state, wait = l_va, copy.deepcopy(model.state_dict()), 0
            else:
                wait += 1
                if wait >= cfg['patience']:
                    print(f'  early stop (legjobb val loss {best:.4f})')
                    break
        model.load_state_dict(best_state)
        torch.save(best_state, os.path.join(out_dir, f'model_fold{k}.pth'))
        _, p_vb, i_vb = run_epoch(model, dl_va, loss_fn)
        vp = df.iloc[i_vb][['Filename', 'Recording', 'Scene_Class'] + LIVE_COLS].copy()
        for i, s in enumerate(SEATS):
            vp[f'p_{s}'] = p_vb[:, i]
        vp.to_csv(os.path.join(out_dir, f'val_predictions_fold{k}.csv'), index=False)
        thr_vec = np.full(len(SEATS), cfg['threshold'], np.float32)
        _, p_te, i_te = run_epoch(model, dl_te, loss_fn)
        oof[i_te] = p_te
        oof_thr[i_te] = thr_vec
        fold_col[i_te] = k
        tmask = np.array([trainable[s] for s in SEATS])
        oof_trainable[i_te] = tmask[None, :]
        pd.DataFrame(hist).to_csv(os.path.join(out_dir, f'history_fold{k}.csv'), index=False)
        meta = {'fold': k, 'epochs_run': len(hist), 'best_val_loss': float(best),
                'train_sec': time.time() - t0, 'n_train': len(tr), 'n_val': len(va), 'n_test': len(te),
                'zone_map': zm, 'zone_map_md5': ed.file_md5(zm), 'zone_map_fallback_zones': zone_fallback}
        fold_meta.append(meta)
        np.savez(fold_file, te=i_te, p_te=p_te, thr=thr_vec, trainable=tmask, n_params=n_params,
                 meta=json.dumps(meta))
        _, sc = tc.zone_report(df.iloc[i_te], p_te, _thr_arg(thr_vec), trainable)
        print(f"  TEST fold {k + 1}: scene-AUROC {sc.get('scene_auroc_living_vs_not', float('nan')):.3f}, "
              f"lokalizáció (kiegyens.) {sc.get('localization_balanced', float('nan')):.3f}, "
              f"micro-F1 {sc.get('micro_f1', float('nan')):.3f}")

    done = ~np.isnan(oof[:, 0])
    y_all = zone_targets(df)
    tr_frac = {s: (float(oof_trainable[done & (y_all[:, i] > 0), i].mean())
                   if (done & (y_all[:, i] > 0)).any() else 1.0) for i, s in enumerate(SEATS)}
    trainable_oof = {s: tr_frac[s] > 0.5 for s in SEATS}
    table, scene = tc.zone_report(df[done], oof[done], _thr_arg(oof_thr[done]), trainable_oof)
    p_scene = np.where(done, np.nan_to_num(oof).max(1), np.nan)
    pred = oof_frame(df, done, oof, p_scene, fold_col)
    scene.update(em.scene_metrics(zone_targets(df[done]).max(1) > 0, p_scene[done],
                                  df[done]['Scene_Class'], cfg['threshold']))
    scene['micro_specificity'] = em.all_metrics(pred, cfg['threshold'], SEATS)[1].get('micro_specificity')
    pred.to_csv(os.path.join(out_dir, 'oof_predictions.csv'), index=False)
    table.to_csv(os.path.join(out_dir, 'zone_report.csv'), index=False)
    tc.recording_report(df[done], oof[done]).to_csv(os.path.join(out_dir, 'recording_report.csv'), index=False)
    extra = {'fold_meta': fold_meta, 'trainable_fraction': tr_frac}
    if is_pc:
        il = pd.concat(info_rows, ignore_index=True)
        tot = il[il['zone'] != 'all'].groupby('zone')[['n_live_windows']].sum()
        hits = il[il['zone'] != 'all'].assign(h=lambda t: t['frac_with_point_in_zone'].fillna(0) * t['n_live_windows'])
        summ = (hits.groupby('zone')['h'].sum() / tot['n_live_windows']).rename('frac_with_point_in_zone')
        summ = pd.concat([tot, summ], axis=1).reset_index()
        n_all = int(summ['n_live_windows'].sum())
        summ.loc[len(summ)] = ['all', n_all, float((summ['frac_with_point_in_zone'].fillna(0)
                                                    * summ['n_live_windows']).sum() / max(n_all, 1))]
        summ.to_csv(os.path.join(out_dir, 'pointcloud_info_loss.csv'), index=False)
        il.to_csv(os.path.join(out_dir, 'pointcloud_info_loss_by_fold.csv'), index=False)
        nv = store['valid'][ed.pointcloud_rows(store, df, np.where(done)[0])].sum(1)
        extra['pointcloud'] = {'avg_points_per_window': float(nv.mean()), 'info_loss': summ.to_dict('records'),
                               'params': store['params']}
        print('\n[pontfelhő] információvesztés (élő ablakok, ahol legalább egy pont a foglalt zónában):')
        print(summ.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    return table, scene, n_params, extra


# --- egy (ág, seed) futás ---
def load_df(cfg):
    csv = cfg['csv'] or os.path.join(cfg['npz_dir'], 'labels_windows.csv')
    return load_window_labels(csv, cfg['npz_dir'], cfg['max_bad_frames'], cfg['drop_uncertain'])


def run_one(cfg, df=None, resume=True, force=False, feature_cache=None, resources=None):
    out_dir = cfg['out_dir']
    summ_path = os.path.join(out_dir, 'summary.json')
    h = cfg_hash(cfg)
    state_path = os.path.join(out_dir, 'run_state.json')
    if os.path.exists(state_path):
        st = json.load(open(state_path))
        if st.get('cfg_hash') != h:
            if not force:
                raise SystemExit(f'{out_dir}: korábbi futás ELTÉRŐ konfigurációval (hash {st.get("cfg_hash")} '
                                 f'vs {h}). Töröld a mappát, vagy futtasd --force-szal.')
            shutil.rmtree(out_dir)
        elif os.path.exists(summ_path) and json.load(open(summ_path)).get('status') == 'complete' and resume:
            print(f'[=] {out_dir}: kész, kihagyva')
            return json.load(open(summ_path))
    os.makedirs(out_dir, exist_ok=True)
    if cfg['model'] != 'legacy' and not os.path.exists(cfg['zone_map']):
        raise SystemExit(f"Hiányzik: {cfg['zone_map']} -> futtasd előbb a calibrate_zones.py-t")
    if df is None:
        df = load_df(cfg)
    folds, fold_seed, df = ed.protocol_folds(df, cfg['n_splits'], cfg['seed'], cfg['fold_seed_mode'],
                                             cfg['fold_seed'], cfg['scenario_groups'])
    fh = ed.folds_hash(df, folds)
    ed.save_json({'cfg_hash': h, 'folds_hash': fh, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}, state_path)
    fa = np.full(len(df), -1)
    for k, (_, te) in enumerate(folds):
        fa[te] = k
    df[['Filename', 'Recording', 'Group']].assign(Fold=fa).to_csv(os.path.join(out_dir, 'fold_assignment.csv'),
                                                                  index=False)
    print(f"[{cfg['arm']} | seed {cfg['seed']}] fold_seed={fold_seed} ({cfg['fold_seed_mode']}), "
          f"foldok hash={fh}, csoportok={df[df['Use']]['Group'].nunique()}"
          f"{' (R2: szcenárió-konfiguráció)' if cfg['scenario_groups'] else ''}")
    t0 = time.time()
    extra = {}
    if cfg['model'] == 'baseline':
        scene, extra = run_baseline_exp(df, folds, cfg, feature_cache)
        table, n_params = None, 7
    else:
        if cfg.get('use_wandb'):
            print('[!] a wandb naplózás az exp_train-ben nincs bekötve; a train_cpd.py-t használd hozzá')
        table, scene, n_params, extra = run_cv_exp(df, folds, cfg, resume=resume)
    summary = {
        'status': 'complete', 'arm': cfg['arm'], 'seed': cfg['seed'], 'fold_seed': fold_seed,
        'folds_hash': fh, 'cfg_hash': h, 'n_params': n_params,
        'input_keys': cfg['input_keys'],
        'cfg': cfg, 'scene': scene, 'resources': resources,
        'zone_table': table.to_dict('records') if table is not None else None,
        'extra': extra, 'wall_sec': time.time() - t0, 'versions': versions(),
        'finished': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    ed.save_json(summary, summ_path)
    keys = ['micro_f1', 'macro_recall', 'micro_specificity', 'localization_balanced',
            'scene_auroc_living_vs_not', 'fp_rate_object_max', 'scene_far_object', 'scene_far_empty']
    print(f"[+] {cfg['arm']} seed {cfg['seed']}: " +
          ', '.join(f'{k} {scene[k]:.3f}' for k in keys if isinstance(scene.get(k), float)))
    return summary


def add_common_args(ap):
    ap.add_argument('--npz-dir', default=tc.CFG['npz_dir'])
    ap.add_argument('--labels-csv', default=None)
    ap.add_argument('--out-root', default='./runs/exp')
    ap.add_argument('--zone-map', default=None)
    ap.add_argument('--pointcloud', default=None)
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--batch-size', type=int, default=None)
    ap.add_argument('--num-workers', type=int, default=None)
    ap.add_argument('--device', default=None)
    ap.add_argument('--smoke', action='store_true', help='füstpróba: 1 fold, 1 epoch')
    ap.add_argument('--fold-seed-mode', choices=['seed', 'fixed'], default='seed',
                    help="'seed' (alap): a fold-felosztást a seed vezérli; 'fixed': --fixed-fold-seed minden seednél")
    ap.add_argument('--fixed-fold-seed', type=int, default=42)
    ap.add_argument('--r1', '--per-fold-zones', dest='r1', action='store_true',
                    help='R1: foldonkénti zónakalibráció a fold tanító felvételeiből')
    ap.add_argument('--r2', '--scenario-groups', dest='r2', action='store_true',
                    help='R2: a 2026_09 kampányban szcenárió-konfiguráció szerinti csoportosítás')
    ap.add_argument('--force', action='store_true', help='eltérő konfigurációjú korábbi futás felülírása')
    ap.add_argument('--no-resume', action='store_true')
    ap.add_argument('--threads', type=int, default=1, help='szálak száma az inferenciaidő-méréshez')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', required=True)
    ap.add_argument('--seed', type=int, required=True)
    add_common_args(ap)
    # egyedi kapcsolók (a C ág három kapcsolója külön-külön is)
    ap.add_argument('--roi-mode', choices=['pool', 'cross_attn'], default=None)
    ap.add_argument('--cross-attn-bias', type=float, default=None)
    ap.add_argument('--no-self-attention', action='store_true')
    ap.add_argument('--no-hard-neg', action='store_true')
    ap.add_argument('--temporal', choices=['lstm', 'transformer', 'mean'], default=None)
    ap.add_argument('--inputs', default=None, help='pl. spatial,resp_power')
    ap.add_argument('--crop-frames', type=int, default=None)
    a = ap.parse_args()
    ov = {'roi_mode': a.roi_mode, 'cross_attn_bias': a.cross_attn_bias,
          'use_self_attention': False if a.no_self_attention else None,
          'no_hard_neg': True if a.no_hard_neg else None, 'temporal': a.temporal,
          'input_keys': a.inputs.split(',') if a.inputs else None, 'crop_frames': a.crop_frames}
    if a.arm in ALIASES:
        print(f'[i] {a.arm} konfigurációja azonos a(z) {ALIASES[a.arm]} ágéval; ettől függetlenül lefuttatom.')
    cfg = resolve_cfg(a.arm, a.seed, a.npz_dir, a.out_root, a.epochs, a.smoke, a.fold_seed_mode,
                      a.fixed_fold_seed, a.r1, a.r2, a.zone_map, a.pointcloud, a.num_workers, a.batch_size,
                      overrides=ov, labels_csv=a.labels_csv)
    cfg['device'] = a.device
    res = None
    try:
        store = None
        if cfg['model'] in ('pointcloud', 'hybrid') and os.path.exists(cfg['pointcloud']):
            from extract_pointcloud import load_store
            store = load_store(cfg['pointcloud'])
        res = measure_resources(cfg, threads=a.threads, store=store)
    except Exception as e:
        print(f'[!] erőforrásmérés sikertelen: {e}')
    run_one(cfg, resume=not a.no_resume, force=a.force, resources=res,
            feature_cache=os.path.join(a.out_root, '_cache', 'baseline_features.csv'))


if __name__ == '__main__':
    main()
