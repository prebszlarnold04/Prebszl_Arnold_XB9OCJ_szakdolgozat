"""A protokoll tesztjei: a seed vezérli a foldokat (azonos seed -> azonos fold minden ágon), a
belső validációs leválasztást, az augmentációt; a rövid ablak kiértékeléskor is érvényes; R1 és
R2 nem szivárogtat; a metrikák egyeznek a train_cpd definícióival."""
import os
import contextlib
import io
import numpy as np
import pandas as pd
import pytest
import torch

import datahandler as dh
import exp_data as ed
import exp_metrics as em
import exp_train as et
import train_cpd as tc
from exp_arms import DEFAULT_ORDER
from label_parser_zala import SEATS, zone_targets


def arm_folds(arm, seed, synth_dir, df, **kw):
    cfg = et.resolve_cfg(arm, seed, synth_dir, '/tmp/unused', **kw)
    folds, fs, d2 = ed.protocol_folds(df.copy(), cfg['n_splits'], cfg['seed'], cfg['fold_seed_mode'],
                                      cfg['fold_seed'], cfg['scenario_groups'])
    return ed.folds_hash(d2, folds), fs


def test_same_seed_same_folds_on_every_arm(synth_dir, synth_df):
    for seed in (42, 43):
        hashes = {arm: arm_folds(arm, seed, synth_dir, synth_df)[0] for arm in DEFAULT_ORDER}
        assert len(set(hashes.values())) == 1, hashes


def test_seed_controls_fold_split(synth_dir, synth_df):
    h = {s: arm_folds('D', s, synth_dir, synth_df) for s in (42, 43, 44, 45, 46)}
    assert all(fs == s for s, (_, fs) in h.items())
    assert len({v[0] for v in h.values()}) == 5               # 5 seed -> 5 különböző felosztás
    assert arm_folds('D', 43, synth_dir, synth_df) == h[43]   # determinisztikus


def test_fixed_mode_reproduces_old_behaviour(synth_dir, synth_df):
    hs = {arm_folds('D', s, synth_dir, synth_df, fold_seed_mode='fixed')[0] for s in (42, 43, 44)}
    assert len(hs) == 1


def test_folds_partition_and_groups(synth_df):
    folds, _, df = ed.protocol_folds(synth_df.copy(), 5, 42)
    te_all = np.concatenate([te for _, te in folds])
    assert len(te_all) == len(set(te_all)) == int(df['Use'].sum())
    for tr, te in folds:
        assert not set(df.iloc[tr]['Group']) & set(df.iloc[te]['Group'])


def test_inner_val_split_seeded(synth_df):
    folds, _, df = ed.protocol_folds(synth_df.copy(), 5, 42)
    tr_all = folds[0][0]
    a = dh.inner_val_split(df, tr_all, 0.2, seed=42)
    b = dh.inner_val_split(df, tr_all, 0.2, seed=42)
    c = dh.inner_val_split(df, tr_all, 0.2, seed=43)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[1], c[1])


def test_r2_scenario_groups(synth_df):
    g = ed.scenario_groups(synth_df)
    new = synth_df['Dataset'] == '2026_09'
    # a csak légzésszámban különböző felvételek egy csoportba kerülnek
    n_rec, n_grp = synth_df[new]['Recording'].nunique(), g[new].nunique()
    assert n_grp < n_rec
    assert (g[~new] == synth_df[~new]['Recording']).all()     # 2026_07: marad a felvétel
    folds, _, df = ed.protocol_folds(synth_df.copy(), 5, 42, use_scenario_groups=True)
    for tr, te in folds:
        assert not set(df.iloc[tr]['Group']) & set(df.iloc[te]['Group'])


def test_r1_zone_map_uses_only_train_recordings(synth_dir, synth_df, tmp_path):
    folds, _, df = ed.protocol_folds(synth_df.copy(), 5, 42)
    tr, te = folds[0]
    p, fb = ed.build_fold_zone_map(df, tr, synth_dir, str(tmp_path / 'zm'))
    log = open(tmp_path / 'zm' / 'calibration_log.txt').read()
    test_recs = set(df.iloc[te]['Recording'])
    assert not any(r in log for r in test_recs)
    m = ed.load_masks(p)
    assert m.shape == (5, 24, 8, 16)


def test_r1_fallback_when_zone_has_no_single_occupant(synth_dir, synth_df, tmp_path):
    """R2 mellett egy zóna összes egyszemélyes felvétele egy csoport -> ha a teszt foldba kerül, a
    tanítóban nincs ilyen. A tartalék ekkor sem üres maszkot ad, és nem használ teszt-adatot."""
    folds, _, df = ed.protocol_folds(synth_df.copy(), 5, 42, use_scenario_groups=True)
    for k, (tr, te) in enumerate(folds):
        p, fb = ed.build_fold_zone_map(df, tr, synth_dir, str(tmp_path / f'zm{k}'))
        m = ed.load_masks(p)
        test_recs = set(df.iloc[te]['Recording'])
        log = open(tmp_path / f'zm{k}' / 'calibration_log.txt').read()
        assert not any(r in log for r in test_recs)
        for s in fb:
            assert m[['D', 'FP', 'RL', 'RC', 'RR'].index(s)].sum() > 0


def test_crop_frames_train_and_eval(synth_dir, synth_df):
    folds, _, df = ed.protocol_folds(synth_df.copy(), 5, 42)
    tr, te = folds[0]
    keys = ['spatial', 'resp_power', 'resp_ratio']
    with contextlib.redirect_stdout(io.StringIO()):
        stats = dh.compute_norm_stats(df.iloc[tr]['Filename'], synth_dir, keys)
    for T in (20, 40, 60):
        aug = dict(tc.CFG['aug'], crop_frames=T)
        tr_ds = ed.WindowDatasetExp(df, tr, synth_dir, stats, keys, augment=True, aug_cfg=aug, seed=1, crop_frames=T)
        te_ds = ed.WindowDatasetExp(df, te, synth_dir, stats, keys, augment=False, aug_cfg=aug, seed=1, crop_frames=T)
        assert tr_ds[0][0]['spatial'].shape == (T, 24, 16)
        assert te_ds[0][0]['spatial'].shape == (T, 24, 16)
        assert te_ds[0][0]['resp_power'].shape == (24, 8, 16)
    full = ed.WindowDatasetExp(df, te, synth_dir, stats, keys, augment=False, aug_cfg=tc.CFG['aug'], seed=1)
    assert full[0][0]['spatial'].shape[0] == 80
    c40 = ed.WindowDatasetExp(df, te, synth_dir, stats, keys, augment=False, aug_cfg=tc.CFG['aug'], seed=1,
                              crop_frames=40)
    assert torch.equal(c40[0][0]['spatial'], full[0][0]['spatial'][20:60])   # középső kivágás


def test_augmentation_seeded(synth_dir, synth_df):
    folds, _, df = ed.protocol_folds(synth_df.copy(), 5, 42)
    tr = folds[0][0]
    keys = ['spatial', 'resp_power', 'resp_ratio']
    with contextlib.redirect_stdout(io.StringIO()):
        stats = dh.compute_norm_stats(df.iloc[tr]['Filename'], synth_dir, keys)

    def sample(seed, torch_seed):
        torch.manual_seed(torch_seed)
        ds = ed.WindowDatasetExp(df, tr, synth_dir, stats, keys, augment=True, aug_cfg=tc.CFG['aug'], seed=seed)
        return ds[0][0]['spatial']
    assert torch.equal(sample(5, 7), sample(5, 7))
    assert not torch.equal(sample(5, 7), sample(6, 7))


def test_metrics_match_train_cpd(synth_df):
    df = synth_df[synth_df['Use']].reset_index(drop=True)
    rng = np.random.default_rng(0)
    y = zone_targets(df)
    probs = np.clip(0.6 * y + 0.4 * rng.random(y.shape), 0, 1).astype(np.float32)
    table, scene = tc.zone_report(df, probs, 0.5)
    pred = df[['Filename', 'Scene_Class'] + [f'Live_{s}' for s in SEATS] + [f'Seat_{s}' for s in SEATS]].copy()
    for i, s in enumerate(SEATS):
        pred[f'p_{s}'] = probs[:, i]
    t2, s2 = em.all_metrics(pred, 0.5, SEATS)
    for k in ['micro_f1', 'micro_recall', 'micro_precision', 'macro_recall', 'macro_f1',
              'localization_balanced', 'localization_acc', 'scene_auroc_living_vs_not', 'fp_rate_object_max',
              'trivial_all_empty_acc']:
        assert scene[k] == pytest.approx(s2[k], nan_ok=True), k
    for c in ['TP', 'FP', 'FN', 'TN', 'recall', 'specificity', 'auroc', 'fp_rate_object']:
        assert np.allclose(table[c].astype(float), t2[c].astype(float), equal_nan=True), c


def test_scene_metrics_basic():
    y = np.array([1, 1, 0, 0, 0, 0], bool)
    p = np.array([0.9, 0.4, 0.6, 0.1, 0.2, 0.7])
    sc = np.array(['Living', 'Living', 'Object', 'Object', 'Empty', 'Empty'])
    m = em.scene_metrics(y, p, sc)
    assert m['scene_sensitivity'] == 0.5 and m['scene_specificity'] == 0.5
    assert m['scene_far_object'] == 0.5 and m['scene_far_empty'] == 0.5


def test_cfg_contains_resolved_settings(synth_dir):
    cfg = et.resolve_cfg('C', 44, synth_dir, '/tmp/unused')
    assert cfg['model_kwargs']['roi_mode'] == 'pool' and cfg['model_kwargs']['use_self_attention'] is False
    assert cfg['hard_neg_neighbor_weight'] == cfg['hard_neg_object_weight'] == 1.0
    assert cfg['seed'] == cfg['fold_seed'] == 44 and cfg['zone_map_md5']
    d = et.resolve_cfg('D', 44, synth_dir, '/tmp/unused')
    assert d['model_kwargs'] == {'roi_mode': 'cross_attn', 'cross_attn_bias': 6.0, 'use_self_attention': True}
    assert (d['hard_neg_neighbor_weight'], d['hard_neg_object_weight']) == (3.0, 2.0)
    # a C három kapcsolója külön-külön is
    one = et.resolve_cfg('D', 44, synth_dir, '/tmp/unused', overrides={'no_hard_neg': True})
    assert one['model_kwargs']['roi_mode'] == 'cross_attn' and one['hard_neg_object_weight'] == 1.0
    assert et.cfg_hash(d) != et.cfg_hash(cfg)
