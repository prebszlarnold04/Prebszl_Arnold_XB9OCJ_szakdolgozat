"""
run_experiments.py - a szakdolgozat összes kísérleti ága x seed, egységes protokollon, folytathatóan.

Könyvtárszerkezet (<out-root> alapból ./runs/exp):
  <out-root>/<ág>/<seed>/        oof_predictions.csv, summary.json, fold{k}.npz, ...
  <out-root>/<ág>/resources.json paraméterszám, FLOPs, CPU inferenciaidő, bemeneti adatméret
  <out-root>/_manifest.json      melyik ág, seed, kapcsoló futott és mikor
  <out-root>/_failures.log       a hibás futások (a többi ág ettől függetlenül fut tovább)
R1 / R2 kapcsolóval az ág könyvtára _R1 / _R2 utótagot kap, így nem keveredik az alapfutással.

Folytathatóság: a kész futást (summary.json status=complete, azonos konfiguráció-hash) kihagyja,
a félbeszakadtat a legutolsó kész foldtól folytatja (fold{k}.npz). Eltérő konfigurációjú régi
futásra hibát ad (--force felülírja).

Példák:
  python run_experiments.py --npz-dir "<...>" --smoke                    # füstpróba: minden ág, 1 fold, 1 epoch
  python run_experiments.py --npz-dir "<...>"                            # a teljes kísérlet (21 ág x 5 seed + A)
  python run_experiments.py --npz-dir "<...>" --arms D,C,Ciso,E1 --seeds 42 43
  python run_experiments.py --npz-dir "<...>" --arms D --r1             # robusztusság: foldonkénti zónatérkép
  python run_experiments.py --list
"""
import os
import sys
import json
import time
import argparse
import traceback

from exp_arms import expand_arms, get_arm, ALIASES, DEFAULT_ORDER, EXTRA_ARMS
import exp_train as et

DEFAULT_SEEDS = [42, 43, 44, 45, 46]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arms', default='all', help="'all' vagy vesszős lista: A,B,C,Ciso,D,E1,E2,E3,E4,E5,E6,I,F ...")
    ap.add_argument('--seeds', type=int, nargs='+', default=None)
    ap.add_argument('--list', action='store_true', help='az ágak listája és kilépés')
    ap.add_argument('--dry-run', action='store_true', help='csak a feloldott konfigurációk kiírása')
    ap.add_argument('--stop-on-error', action='store_true')
    ap.add_argument('--run-aliases', action='store_true', help='az azonos konfigurációjú ágakat (E4_6 = D) is futtassa')
    et.add_common_args(ap)
    a = ap.parse_args()

    if a.list:
        for arm in DEFAULT_ORDER + sorted(EXTRA_ARMS):
            s = get_arm(arm)
            print(f"{arm:7s} {s['kind']:10s} {s['question']:10s} {s['paradigm']}"
                  f"{'  [= ' + ALIASES[arm] + ']' if arm in ALIASES else ''}"
                  f"{'  [kiegészítő]' if arm in EXTRA_ARMS else ''}")
        return

    if a.smoke and a.out_root == './runs/exp':
        a.out_root = './runs/smoke'
    seeds = a.seeds or (DEFAULT_SEEDS[:1] if a.smoke else DEFAULT_SEEDS)
    arms = expand_arms(a.arms)
    os.makedirs(a.out_root, exist_ok=True)
    tag = ('_R1' if a.r1 else '') + ('_R2' if a.r2 else '')
    plan = [(arm, s) for arm in arms for s in seeds if a.run_aliases or arm not in ALIASES]
    skipped_alias = [arm for arm in arms if arm in ALIASES and not a.run_aliases]
    print(f'[terv] {len(plan)} futás: {len(arms)} ág x {len(seeds)} seed {seeds}'
          f"{' | FÜSTPRÓBA (1 fold, 1 epoch)' if a.smoke else ''}{' | ' + tag if tag else ''}")
    if skipped_alias:
        print(f'[terv] azonos konfiguráció, nem fut újra (az aggregálás átveszi): '
              f'{[f"{x} = {ALIASES[x]}" for x in skipped_alias]}')

    cfgs = {}
    for arm, s in plan:
        cfgs[(arm, s)] = et.resolve_cfg(arm, s, a.npz_dir, a.out_root, a.epochs, a.smoke, a.fold_seed_mode,
                                        a.fixed_fold_seed, a.r1, a.r2, a.zone_map, a.pointcloud,
                                        a.num_workers, a.batch_size, labels_csv=a.labels_csv)
        cfgs[(arm, s)]['device'] = a.device
    if a.dry_run:
        for (arm, s), c in cfgs.items():
            print(f"{arm:7s} seed {s}: model={c['model']} kw={c['model_kwargs']} inputs={c['input_keys']} "
                  f"hn={c['hard_neg_neighbor_weight']}/{c['hard_neg_object_weight']} crop={c['crop_frames']} "
                  f"fold_seed={c['fold_seed']} R1={c['per_fold_zones']} R2={c['scenario_groups']} -> {c['out_dir']}")
        return

    # pontfelhő kinyerése, ha F ág is fut és még nincs meg (rögzített CFAR-paraméterek, foldfüggetlen)
    PC_MODELS = ('pointcloud', 'hybrid')
    if any(cfgs[k]['model'] in PC_MODELS for k in cfgs):
        pc = next(cfgs[k]['pointcloud'] for k in cfgs if cfgs[k]['model'] in PC_MODELS)
        if not os.path.exists(pc):
            print(f'[pontfelhő] {pc} nem létezik -> kinyerés a rögzített CFAR-paraméterekkel')
            from extract_pointcloud import extract_all
            extract_all(a.npz_dir, a.labels_csv, pc, a.zone_map)
            for k in cfgs:
                if cfgs[k]['model'] in PC_MODELS:
                    cfgs[k]['pointcloud_md5'] = et.ed.file_md5(pc)

    manifest_path = os.path.join(a.out_root, '_manifest.json')
    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {'runs': []}
    manifest.setdefault('invocations', []).append({'argv': sys.argv, 'time': time.strftime('%Y-%m-%d %H:%M:%S')})

    df = None
    resources = {}
    t_start, n_done = time.time(), 0
    for i, (arm, s) in enumerate(plan):
        cfg = cfgs[(arm, s)]
        arm_dir = os.path.dirname(cfg['out_dir'])
        os.makedirs(arm_dir, exist_ok=True)
        rp = os.path.join(arm_dir, 'resources.json')
        if arm not in resources:
            if os.path.exists(rp):
                resources[arm] = json.load(open(rp))
            else:
                try:
                    store = None
                    if cfg['model'] in ('pointcloud', 'hybrid'):
                        from extract_pointcloud import load_store
                        store = load_store(cfg['pointcloud'])
                    resources[arm] = et.measure_resources(cfg, threads=a.threads, store=store)
                    et.ed.save_json(resources[arm], rp)
                    r = resources[arm]
                    print(f"[erőforrás] {arm}: {r.get('params'):,} paraméter, "
                          f"{r.get('flops', float('nan')) / 1e9:.3f} GFLOP, {r.get('cpu_ms_median', float('nan')):.1f} ms "
                          f"(CPU, {a.threads} szál)"
                          + (f" + CFAR {r['cfar_ms_median']:.2f} ms" if r.get('cfar_ms_median') else '')
                          + f", bemenet {r.get('input_bytes'):,} B ({r.get('input_keys')})")
                except Exception as e:
                    print(f'[!] {arm}: erőforrásmérés sikertelen: {e}')
                    resources[arm] = None
        if df is None:
            df = et.load_df(cfg)
        t0 = time.time()
        try:
            et.run_one(cfg, df=df.copy(), resume=not a.no_resume, force=a.force, resources=resources[arm],
                       feature_cache=os.path.join(a.out_root, '_cache', 'baseline_features.csv'))
            status = 'complete'
        except SystemExit as e:
            status = f'error: {e}'
            print(f'[!] {arm} seed {s}: {e}')
            if a.stop_on_error:
                raise
        except Exception:
            tb = traceback.format_exc().splitlines()
            where = [l.strip() for l in tb if l.strip().startswith('File ')][-1:]
            status = 'error: ' + tb[-1] + (' @ ' + where[0].replace('File ', '') if where else '')
            with open(os.path.join(a.out_root, '_failures.log'), 'a') as f:
                f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {arm} seed {s}\n{traceback.format_exc()}")
            print(f'[!] {arm} seed {s} HIBA, részletek: _failures.log')
            if a.stop_on_error:
                raise
        n_done += 1
        el = time.time() - t_start
        eta = el / n_done * (len(plan) - n_done)
        manifest['runs'] = [r for r in manifest['runs'] if not (r['arm'] == arm + tag and r['seed'] == s)]
        manifest['runs'].append({'arm': arm + tag, 'seed': s, 'status': status, 'sec': round(time.time() - t0, 1),
                                 'out_dir': cfg['out_dir'], 'smoke': a.smoke})
        et.ed.save_json(manifest, manifest_path)
        print(f'[haladás] {n_done}/{len(plan)} | eltelt {el / 60:.1f} perc | becsült hátralévő {eta / 60:.1f} perc')

    bad = [r for r in manifest['runs'] if r['status'] != 'complete']
    print(f"\n[kész] {len(plan) - len([r for r in bad if (r['arm'], r['seed']) in plan])}/{len(plan)} sikeres futás. "
          f"Összesítés: python aggregate_results.py --root {a.out_root}")
    if bad:
        print('[!] hibás futások:', [(r['arm'], r['seed'], r['status'][:80]) for r in bad])


if __name__ == '__main__':
    main()
