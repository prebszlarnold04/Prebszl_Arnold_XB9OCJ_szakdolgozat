"""H1 (cpd_model_hybrid, exp_data.HybridDataset) és a konfiguráció tesztjei."""
import os
import numpy as np
import torch

import exp_train as et
import exp_data as ed
import extract_pointcloud as xp
import datahandler as dh
from exp_arms import expand_arms


def _model(synth_dir):
    cfg = et.resolve_cfg('H1', 42, synth_dir, '/tmp/unused')
    torch.manual_seed(0)
    masks = np.load(os.path.join(synth_dir, 'zone_map.npz'))['masks']
    return cfg, et.build_model(cfg), masks


def test_h1_config_isolated(synth_dir):
    cfg = et.resolve_cfg('H1', 42, synth_dir, '/tmp/unused')
    assert cfg['model'] == 'hybrid' and cfg['pointcloud'].endswith('pointcloud_k64.npz')
    assert et.dense_keys(cfg) == ['spatial', 'resp_power', 'resp_ratio']
    d = et.resolve_cfg('D', 42, synth_dir, '/tmp/unused')
    assert 'pointcloud' not in d and 'pc_aug' not in d          # a D konfigurációja (és hash-e) változatlan
    assert 'H1' not in expand_arms('all')                         # kiegészítő ág, csak kérésre fut


def test_branch_tokens_equal_parent_models(synth_dir):
    cfg, model, masks = _model(synth_dir)
    model.eval()
    x = et.example_inputs(cfg, masks, batch=2)
    with torch.no_grad():
        # a fej helyén Identity áll, így a szülőmodell forward-ja maga a zónatoken
        assert torch.allclose(model.dense(x), model.dense_tokens(x), atol=1e-6)
        assert torch.allclose(model.sparse(x), model.sparse_tokens(x), atol=1e-6)


def test_h1_resources_and_cost(synth_dir):
    cfg, model, masks = _model(synth_dir)
    d_cfg = et.resolve_cfg('D', 42, synth_dir, '/tmp/unused')
    store = xp.load_store(os.path.join(synth_dir, 'pointcloud_k64.npz'))
    r = et.measure_resources(cfg, n_runs=2, store=store)
    rd = et.measure_resources(d_cfg, n_runs=2)
    assert r['flops'] > rd['flops']                               # a H1 nem takarít meg számítást
    assert r['input_bytes'] == rd['input_bytes'] + 64 * 5 * 4
    assert r['cfar_ms_median'] > 0


def test_dataset_shift_matches_dense(synth_dir, synth_df):
    store = xp.load_store(os.path.join(synth_dir, 'pointcloud_k64.npz'))
    masks = ed.load_masks(os.path.join(synth_dir, 'zone_map.npz'))
    idx = np.where(synth_df['Use'])[0][:12]
    keys = ['spatial', 'resp_power', 'resp_ratio']
    stats = dh.compute_norm_stats(synth_df.iloc[idx]['Filename'], synth_dir, keys)
    for k in keys:   # egységes statisztika: a range-eltolás így felcserélhető a normalizálással
        n = len(stats[k]['mean'])
        stats[k] = {'mean': [0.0] * n, 'std': [1.0] * n}
    fst = {'mean': [0.0] * 5, 'std': [1.0] * 5}
    aug = dict(time_reverse=0.0, gain_jitter_db=0.0, range_shift=1, az_shift=0, noise_std=0.0)
    pc_aug = dict(point_dropout=0.0, jitter=None)
    plain = ed.HybridDataset(synth_df, idx, synth_dir, stats, keys, store, masks, fst, augment=False)
    seen = set()
    for ts in range(6):
        torch.manual_seed(ts)
        ds = ed.HybridDataset(synth_df, idx, synth_dir, stats, keys, store, masks, fst, augment=True,
                              aug_cfg=aug, pc_aug_cfg=pc_aug, seed=7)
        for i in range(len(idx)):
            xa, _, _ = ds[i]
            xp_, _, _ = plain[i]
            _, rsh = ed.dense_aug_draws(7, i, ds.dense.aug_cfg)
            seen.add(rsh)
            ref = np.clip(np.roll(xp_['spatial'].numpy(), rsh, axis=1), -6, 6)
            assert np.allclose(xa['spatial'].numpy(), ref, atol=1e-5)
            va, vp = xa['pc_valid'].numpy() > 0, xp_['pc_valid'].numpy() > 0
            both = va & vp
            assert np.allclose(xa['pc_feat'].numpy()[both, 0],
                               xp_['pc_feat'].numpy()[both, 0] + rsh * float(store['params']['range_res']), atol=1e-4)
    assert seen - {0}                                              # volt nem nulla eltolás is


def test_dataset_gain_matches_dense(synth_dir, synth_df):
    """Az erősítési (dB) augmentáció: a pontfelhő teljesítményjellemzője ugyanazt az eltolást kapja,
    mint a sűrű spatial térkép ugyanabban a mintában (range-eltolás nélkül)."""
    store = xp.load_store(os.path.join(synth_dir, 'pointcloud_k64.npz'))
    masks = ed.load_masks(os.path.join(synth_dir, 'zone_map.npz'))
    idx = np.where(synth_df['Use'])[0][:12]
    keys = ['spatial', 'resp_power', 'resp_ratio']
    stats = dh.compute_norm_stats(synth_df.iloc[idx]['Filename'], synth_dir, keys)
    for k in keys:   # egységnyi szórás, a középérték marad: így x_aug = x + gain, ahol nincs vágás
        stats[k] = {'mean': stats[k]['mean'], 'std': [1.0] * len(stats[k]['std'])}
    fst = {'mean': [0.0] * 5, 'std': [1.0] * 5}
    aug = dict(time_reverse=0.0, gain_jitter_db=2.5, range_shift=0, az_shift=0, noise_std=0.0)
    pc_aug = dict(point_dropout=0.0, jitter=None)
    plain = ed.HybridDataset(synth_df, idx, synth_dir, stats, keys, store, masks, fst, augment=False)
    torch.manual_seed(3)
    ds = ed.HybridDataset(synth_df, idx, synth_dir, stats, keys, store, masks, fst, augment=True,
                          aug_cfg=aug, pc_aug_cfg=pc_aug, seed=11)
    gains = []
    for i in range(len(idx)):
        xa, _, _ = ds[i]
        xp_, _, _ = plain[i]
        gain, rsh = ed.dense_aug_draws(11, i, ds.dense.aug_cfg)
        assert rsh == 0
        gains.append(gain)
        xs = xp_['spatial'].numpy()
        ok = np.abs(xs) < 3.0                                      # a ±6-os vágástól távoli cellák
        assert ok.any()
        assert np.allclose(xa['spatial'].numpy()[ok], xs[ok] + gain, atol=1e-4)
        v = xa['pc_valid'].numpy() > 0
        assert np.allclose(xa['pc_feat'].numpy()[v, 3], xp_['pc_feat'].numpy()[v, 3] + gain, atol=1e-4)
    assert np.abs(gains).max() > 0
