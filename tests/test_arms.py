"""Ágankénti egységtesztek: a forward lefut, a kimenet (B, 5), a gradiens végigfolyik, és a
paraméterszám pontosan az elvárt módon változik a D-hez képest."""
import os
import numpy as np
import pytest
import torch

import exp_train as et
from exp_arms import DEFAULT_ORDER, EXTRA_ARMS, ALIASES, get_arm
import cpd_model_zone
import cpd_model_zone_exp

DL_ARMS = [a for a in DEFAULT_ORDER + sorted(EXTRA_ARMS) if get_arm(a)['kind'] != 'baseline']
B = 3


def build(arm, synth_dir):
    cfg = et.resolve_cfg(arm, 42, synth_dir, '/tmp/unused')
    torch.manual_seed(0)
    return cfg, et.build_model(cfg)


def params(arm, synth_dir):
    return et.count_params(build(arm, synth_dir)[1])


@pytest.mark.parametrize('arm', DL_ARMS)
def test_forward_shape_and_grad(arm, synth_dir):
    cfg, model = build(arm, synth_dir)
    masks = np.load(os.path.join(synth_dir, 'zone_map.npz'))['masks']
    x = et.example_inputs(cfg, masks, batch=B)
    out = et.logits_of(model.train(), x)
    assert out.shape == (B, 5)
    assert torch.isfinite(out).all()
    out.sum().backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    # a pontfelhős modell 'no_point' beágyazása csak üres zónánál kap gradienst
    assert all(n.split('.')[-1] == 'no_point' for n in missing), missing
    model.eval()
    with torch.no_grad():
        assert et.logits_of(model, x).shape == (B, 5)


def test_d_param_count_matches_thesis(synth_dir):
    assert params('D', synth_dir) == 283_009          # a dolgozat architektúra-táblázata szerint


def test_param_deltas(synth_dir):
    p = {a: params(a, synth_dir) for a in DL_ARMS}
    D = p['D']
    cross_attn = 64 * 5 + 2 * (64 * 64 + 64)          # q + k_proj + v_proj
    self_attn = D - p['E1']
    lstm = 4 * 48 * (96 + 48 + 2) * 2                 # BiLSTM, 2 irány, kettős bias
    assert D - p['Ciso'] == cross_attn == 8_640
    assert self_attn == 167_472                       # a dolgozat architektúra-táblázata szerint
    assert p['C'] == D - cross_attn - self_attn
    assert D - p['E5'] == lstm == 56_064
    for a in ['E2', 'E4_0', 'E4_1.5', 'E4_3', 'E4_6', 'E4_12', 'E6_20', 'E6_40', 'E6_60']:
        assert p[a] == D, a                           # csak adat/súlyozás/prior változik
    assert p['E3'] > p['E5']                          # a transzformátor-blokknak van paramétere
    assert p['E3'] == p['E3np']
    assert p['I2'] == p['I3'] < D                     # egy légzéstérkép -> kisebb stat_proj
    assert p['I1'] < p['I2'] and p['I4'] < p['I1']
    assert p['F2'] - p['F1'] == self_attn             # ugyanaz az önfigyelem-réteg, mint a D-ben
    assert p['B'] > 0


def test_exp_model_identical_to_zone_model(synth_dir):
    """A ZoneROICPDExp alapkapcsolókkal pontosan a ZoneROICPD: azonos paraméterek, azonos
    state_dict-kulcsok, azonos seednél azonos kimenet -> az ablációk egyetlen változtatást jelentenek."""
    zm = os.path.join(synth_dir, 'zone_map.npz')
    kw = dict(roi_mode='cross_attn', cross_attn_bias=6.0, use_self_attention=True)
    torch.manual_seed(1)
    a = cpd_model_zone.build(zm, **kw).eval()
    torch.manual_seed(1)
    b = cpd_model_zone_exp.build(zm, **kw).eval()
    assert list(a.state_dict()) == list(b.state_dict())
    for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(va, vb), ka
    x = {'spatial': torch.randn(2, 80, 24, 16), 'resp_power': torch.randn(2, 24, 8, 16),
         'resp_ratio': torch.randn(2, 24, 8, 16)}
    with torch.no_grad():
        assert torch.allclose(a(x), b(x), atol=1e-6)


@pytest.mark.parametrize('arm', ['D', 'E3', 'E3np', 'E5', 'I1'])
@pytest.mark.parametrize('T', [20, 40, 60, 80])
def test_short_windows(arm, T, synth_dir):
    _, model = build(arm, synth_dir)
    x = {'spatial': torch.randn(2, T, 24, 16), 'resp_power': torch.randn(2, 24, 8, 16),
         'resp_ratio': torch.randn(2, 24, 8, 16)}
    with torch.no_grad():
        assert model.eval()(x).shape == (2, 5)


def test_transformer_uses_order_only_with_pe(synth_dir):
    """Pozíciókódolás nélkül a transzformátor-ág a frame-sorrendre érzéketlen (halmazmodell)."""
    x = {'spatial': torch.randn(1, 40, 24, 16), 'resp_power': torch.randn(1, 24, 8, 16),
         'resp_ratio': torch.randn(1, 24, 8, 16)}
    xr = dict(x, spatial=x['spatial'][:, torch.randperm(40)])
    _, np_model = build('E3np', synth_dir)
    _, pe_model = build('E3', synth_dir)
    with torch.no_grad():
        assert torch.allclose(np_model.eval()(x), np_model(xr), atol=1e-5)
        assert not torch.allclose(pe_model.eval()(x), pe_model(xr), atol=1e-5)


def test_alias_is_identical_config():
    for alias, target in ALIASES.items():
        a, t = get_arm(alias), get_arm(target)
        for k in ['kind', 'model_kwargs', 'input_keys', 'hard_neg_neighbor_weight', 'hard_neg_object_weight',
                  'crop_frames']:
            assert a[k] == t[k], (alias, k)


def test_resources_fields(synth_dir):
    cfg = et.resolve_cfg('D', 42, synth_dir, '/tmp/unused')
    r = et.measure_resources(cfg, n_runs=3)
    assert r['params'] == 283_009 and r['input_bytes'] == 4 * (80 * 24 * 16 + 2 * 24 * 8 * 16)
    assert r['flops_lstm'] == 2 * 2 * 80 * 5 * 4 * 48 * (96 + 48)
    assert r['flops'] > r['flops_lstm'] > 0 and r['cpu_ms_median'] > 0
