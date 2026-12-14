"""Az F ág tesztjei: CA-CFAR, pontkinyerés, zónahozzárendelés, augmentáció, információvesztés."""
import numpy as np
import pandas as pd
import torch

import extract_pointcloud as xp
import exp_data as ed
from label_parser_zala import SEATS


def test_alpha_for_default_window():
    det, noise, alpha, n = xp.ca_cfar_2d(np.ones((24, 16)), (1, 1), (3, 2), 1e-3)
    assert n[12, 8] == 54
    assert abs(alpha[12, 8] - 54 * (1e-3 ** (-1 / 54) - 1)) < 1e-9
    assert 8.6 < 10 * np.log10(alpha[12, 8]) < 8.8
    assert not det.any()                      # konstans térképen nincs detekció


def test_planted_peak_detected_and_false_alarm_rate():
    rng = np.random.default_rng(0)
    hits, fa, cells = 0, 0, 0
    for _ in range(200):
        p = rng.exponential(1.0, (24, 16))
        p[10, 5] = 60.0
        det, *_ = xp.ca_cfar_2d(p, (1, 1), (3, 2), 1e-3)
        hits += det[10, 5]
        m = np.ones_like(det)
        m[8:13, 3:8] = False
        fa += det[m].sum()
        cells += m.sum()
    assert hits == 200
    assert fa / cells < 5e-3                  # nagyságrendileg a névleges Pfa


def test_extract_window_sorted_and_padded():
    rng = np.random.default_rng(1)
    rp = 10 * np.log10(rng.exponential(1.0, (24, 8, 16)))
    rp[5, 3, 4] += 25
    rp[13, 4, 13] += 20
    rr = rng.random((24, 8, 16))
    pts, idx, valid, n_det, alld = xp.extract_window(rp, rr, dict(xp.DEFAULT_PARAMS, k=8))
    assert pts.shape == (8, 5) and idx.shape == (8, 3) and valid.dtype == bool
    n = valid.sum()
    assert 2 <= n <= 8 and n == min(8, n_det)
    assert np.all(np.diff(pts[:n, 3]) <= 0)    # teljesítmény szerint csökkenő
    assert tuple(idx[0]) == (5, 3, 4)
    assert abs(pts[0, 0] - (5 + 4) * xp.RANGE_RES_M) < 1e-6
    assert pts[0, 4] == np.float32(rr[5, 3, 4])
    assert np.all(pts[n:] == 0)


def test_zone_of_points():
    masks = np.zeros((5, 24, 8, 16), np.float32)
    masks[0, 4:7, 2:5, 3:6] = 0.5
    masks[1, 4:7, 2:5, 5:9] = 1.0                 # átfed: a nagyobb súly nyer
    idx = np.array([[5, 3, 4], [5, 3, 5], [20, 0, 0], [5, 3, 4]])
    valid = np.array([True, True, True, False])
    z = xp.zone_of_points(idx, valid, masks)
    assert list(z) == [0, 1, -1, -1]


def test_dataset_range_shift_reassigns_zone(synth_dir, synth_df):
    store = xp.load_store(f'{synth_dir}/pointcloud_k64.npz')
    masks = ed.load_masks(f'{synth_dir}/zone_map.npz')
    idx = np.where(synth_df['Use'])[0][:8]
    st = ed.pointcloud_feat_stats(store, synth_df, idx)
    ds = ed.PointCloudDataset(synth_df, idx, store, masks, st, augment=False)
    x, y, i = ds[0]
    assert x['pc_feat'].shape == (64, 5) and x['pc_valid'].shape == (64,) and x['pc_zone'].shape == (64,)
    assert torch.all(x['pc_feat'][x['pc_valid'] == 0] == 0)
    zone_ref = xp.zone_of_points(store['idx'][store['index'][synth_df.iloc[idx[0]]['Filename']]].astype(int),
                                 store['valid'][store['index'][synth_df.iloc[idx[0]]['Filename']]], masks)
    assert np.array_equal(x['pc_zone'].numpy(), zone_ref)
    aug = ed.PointCloudDataset(synth_df, idx, store, masks, st, augment=True,
                               aug_cfg=dict(point_dropout=0.0, jitter=None, range_shift=3, gain_jitter_db=0))
    torch.manual_seed(0)
    changed = any(not torch.equal(aug[k][0]['pc_zone'], ds[k][0]['pc_zone']) for k in range(len(idx)))
    assert changed


def test_info_loss_counts():
    df = pd.DataFrame({f'Live_{s}': [0, 0] for s in SEATS})
    df.loc[0, 'Live_D'] = 1
    df.loc[1, 'Live_D'] = 1
    masks = np.zeros((5, 24, 8, 16), np.float32)
    masks[0, 5, 3, 4] = 1
    idx = np.zeros((2, 4, 3), np.int16)
    idx[0, 0] = (5, 3, 4)
    valid = np.array([[True, False, False, False], [True, False, False, False]])
    il = xp.info_loss(df, idx, valid, masks, SEATS)
    d = il.set_index('zone')
    assert d.loc['D', 'frac_with_point_in_zone'] == 0.5 and d.loc['D', 'n_live_windows'] == 2
