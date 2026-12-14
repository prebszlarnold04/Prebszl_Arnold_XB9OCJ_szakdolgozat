"""Végponttól végpontig füstpróba a szintetikus adaton (1 fold, 1 epoch): a futtató, a
folytatás és az összesítő együtt működik, és minden ág OOF-kimenete ugyanazt a sémát adja
(öt zónavalószínűség + jelenetpontszám; az A ágnál a zónaoszlopok üresek)."""
import os
import sys
import json
import contextlib
import io
import pandas as pd

import run_experiments
import aggregate_results
import hybrid_oof

ARMS = 'A,B,D,E6_20,I4,F2,H1'


def _run(mod, argv):
    old = sys.argv
    sys.argv = argv
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            mod.main()
    finally:
        sys.argv = old


def test_smoke_runner_and_aggregate(synth_dir, tmp_path):
    root = str(tmp_path / 'smoke')
    argv = ['run_experiments.py', '--npz-dir', synth_dir, '--smoke', '--out-root', root,
            '--num-workers', '0', '--arms', ARMS]
    _run(run_experiments, argv)
    man = json.load(open(os.path.join(root, '_manifest.json')))
    bad = [r for r in man['runs'] if r['status'] != 'complete']
    if bad:
        log = os.path.join(root, '_failures.log')
        raise AssertionError('Hibás futások:\n' + '\n'.join(f"{r['arm']}: {r['status']}" for r in bad)
                             + ('\n\n' + open(log).read() if os.path.exists(log) else ''))
    schema = None
    for arm in ARMS.split(','):
        d = os.path.join(root, arm, '42')
        s = json.load(open(os.path.join(d, 'summary.json')))
        assert s['status'] == 'complete' and s['seed'] == s['fold_seed'] == 42
        assert s['cfg']['n_folds_run'] == 1 and s['cfg']['epochs'] == 1
        oof = pd.read_csv(os.path.join(d, 'oof_predictions.csv'))
        cols = [c for c in oof.columns if c.startswith('p_')] + ['Fold']
        schema = schema or cols
        assert cols == schema, arm
        assert set(oof['Fold']) == {0}
        assert os.path.exists(os.path.join(root, arm, 'resources.json'))
    assert os.path.exists(os.path.join(root, 'F2', '42', 'pointcloud_info_loss.csv'))
    rf = json.load(open(os.path.join(root, 'F2', 'resources.json')))
    assert rf['cfar_ms_median'] > 0 and rf['total_ms_median'] > rf['cpu_ms_median']
    assert 'cfar_ms_median' not in json.load(open(os.path.join(root, 'D', 'resources.json')))
    # folytatás: minden kész futást kihagy
    _run(run_experiments, argv)
    _run(aggregate_results, ['aggregate_results.py', '--root', root])
    agg = os.path.join(root, '_aggregate')
    for f in ['results_long.csv', 'results_by_seed.csv', 'results_by_arm.csv', 'results_by_arm.md',
              'results_scene_level.md', 'confusion_D.csv', 'localization_D.csv', 'pointcloud_info_loss_F2.csv']:
        assert os.path.exists(os.path.join(agg, f)), f
    long = pd.read_csv(os.path.join(agg, 'results_long.csv'))
    assert list(long.columns) == ['arm', 'seed', 'fold', 'zone', 'metric', 'value']
    md = open(os.path.join(agg, 'results_by_arm.md')).read()
    assert 'CFAR (CPU, ms)' in md
    assert '—' not in md                          # a dolgozatba szánt táblában nincs gondolatjel
    # H0: késői fúzió a kész OOF-okból (D + F2, D + I4)
    _run(hybrid_oof, ['hybrid_oof.py', '--root', root, '--cheap', 'F2,I4'])
    hy = os.path.join(root, '_hybrid')
    for f in ['h0_by_seed.csv', 'h0_summary.csv', 'h0_summary.md', 'h0_complementarity.csv', 'h0_curve.csv',
              'h0_decision.md', 'h0_tradeoff.png']:
        assert os.path.exists(os.path.join(hy, f)), f
    h0 = pd.read_csv(os.path.join(hy, 'h0_by_seed.csv'))
    assert set(h0['pair']) == {'D+F2', 'D+I4'}
    d_row = h0[(h0['pair'] == 'D+F2') & (h0['method'] == 'D')].iloc[0]
    d_sum = json.load(open(os.path.join(root, 'D', '42', 'summary.json')))
    assert abs(d_row['micro_f1'] - d_sum['scene']['micro_f1']) < 1e-9      # ugyanaz a metrika, mint az ágé
    cas = h0[h0['method'] == 'kaszkád r=1']
    assert ((cas['pass_frac'] >= 0) & (cas['pass_frac'] <= 1)).all()
    assert '—' not in open(os.path.join(hy, 'h0_summary.md')).read()
    by_arm = pd.read_csv(os.path.join(agg, 'results_by_arm.csv'))
    assert set(by_arm['arm']) == set(ARMS.split(',')) | {'E4_6'}   # az alias a D futásait kapja
