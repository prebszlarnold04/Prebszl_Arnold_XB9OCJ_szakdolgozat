"""
make_synthetic_dataset.py - kis, szintetikus adathalmaz a tesztekhez és a füstpróbához.

Ugyanazt a sémát írja, mint az aggregated_dataset_extractor.py (labels_windows.csv oszlopai, ablak-npz kulcsai és
alakjai, float16), így a teljes pipeline (calibrate_zones, extract_pointcloud, exp_train,
run_experiments, aggregate_results) valódi adat nélkül végigfuttatható. A jel fizikailag
egyszerűsített: élő ülésnél a zóna közepén légzéssáv-csúcs és periodikus mikromozgás, tárgynál
csak statikus visszaverődés.

  python tests/make_synthetic_dataset.py --out /tmp/cpd_synth
"""
import os
import argparse
import numpy as np
import pandas as pd

SEATS = ['D', 'FP', 'RL', 'RC', 'RR']
T, R, EL, AZ = 80, 24, 8, 16
CENTER = {'D': (5, 3, 4), 'FP': (5, 3, 11), 'RL': (13, 4, 3), 'RC': (13, 4, 8), 'RR': (13, 4, 13)}
CODE = {'empty': 'E', 'human': 'H', 'dummy': 'D', 'object': 'O'}
REAL_COLUMNS = ['Filename', 'Recording', 'Win_Idx', 'Start_Frame', 'Frames', 'T_Start_s', 'N_Bad_Frames',
                'Seat_D', 'Seat_FP', 'Seat_RL', 'Seat_RC', 'Seat_RR', 'Live_D', 'Live_FP', 'Live_RL',
                'Live_RC', 'Live_RR', 'N_Human', 'N_Object', 'Scene_Class', 'Dataset', 'Scenario_ID',
                'Vehicle', 'Behaviour', 'Outside', 'Window', 'Engine', 'AC', 'Door', 'BPM', 'Scenario_Note',
                'Label_Uncertain', 'Label_Issues', 'Label_Corrected', 'Timestamp', 'Session', 'Local_Time']


def blob(center, sig=(1.5, 1.2, 1.5)):
    r, e, a = np.meshgrid(np.arange(R), np.arange(EL), np.arange(AZ), indexing='ij')
    c = center
    return np.exp(-((r - c[0]) ** 2 / (2 * sig[0] ** 2) + (e - c[1]) ** 2 / (2 * sig[1] ** 2)
                    + (a - c[2]) ** 2 / (2 * sig[2] ** 2)))


def window(seats, rng):
    resp = 30 + rng.gamma(20, 0.08, (R, EL, AZ)) * 10 - 16
    ratio = np.clip(0.15 + 0.05 * rng.standard_normal((R, EL, AZ)), 0, 1)
    t = np.arange(T) * 0.1
    sp = 40 + 2.0 * rng.standard_normal((T, R, AZ))
    spe = 40 + 2.0 * rng.standard_normal((T, R, EL))
    stat = 55 + 1.0 * rng.standard_normal((T, R, AZ))
    for s, v in seats.items():
        b = blob(CENTER[s])
        if v == 'human':
            resp += 14 * b
            ratio = np.clip(ratio + 0.6 * b, 0, 1)
            br = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.2, 0.4) * t + rng.uniform(0, 6))
            sp += 10 * br[:, None, None] * b.max(1)[None]
            spe += 10 * br[:, None, None] * b.max(2)[None]
        if v in ('human', 'dummy', 'object'):
            stat += 8 * b.max(1)[None]
    live = 10 * np.log10((10 ** (sp / 10)).sum(2))
    f16 = np.float16
    return {'spatial': sp.astype(f16), 'spatial_el': spe.astype(f16), 'spatial_static': stat.astype(f16),
            'liveness': live.astype(f16), 'resp_power': resp.astype(f16), 'resp_ratio': ratio.astype(f16)}


def scenarios():
    """(név, kampány, ülések, viselkedés, bpm) lista: egyszemélyes (statikus) minden ülésre több
    légzésszámmal (R2-höz), kétszemélyesek, tárgyas, bábus és üres jelenetek."""
    out, sid = [], 0
    E = 'empty'

    def seats(**kw):
        d = {s: E for s in SEATS}
        d.update(kw)
        return d
    for s in SEATS:
        for bpm in (10, 16, 30):
            sid += 1
            out.append(('2026_09', seats(**{s: 'human'}), 'static', bpm, sid))
    for a, b in [('D', 'RR'), ('FP', 'RC'), ('RL', 'RR'), ('D', 'FP'), ('RL', 'RC')]:
        for bpm in (12, 20):
            sid += 1
            out.append(('2026_09', seats(**{a: 'human', b: 'human'}), 'static', bpm, sid))
    for s in SEATS:
        sid += 1
        out.append(('2026_09', seats(**{s: 'object'}), 'static', None, sid))
        sid += 1
        out.append(('2026_09', seats(**{s: 'dummy'}), 'static', None, sid))
    for _ in range(5):
        sid += 1
        out.append(('2026_09', seats(), 'static', None, sid))
    for s in ['RL', 'RR', 'FP']:
        sid += 1
        out.append(('2026_07', seats(**{s: 'human'}), 'static', None, sid))
    sid += 1
    out.append(('2026_07', seats(D='human', RR='dummy'), 'dynamic', None, sid))
    return out


def name_of(camp, st, beh, bpm, sid):
    if camp == '2026_09':
        codes = '_'.join(CODE[st[s]] for s in SEATS)
        return f"{sid // 10 + 1}-{sid % 10}-1-{sid}_prius_{codes}_{beh}_out-none_close" + (f'_{bpm}' if bpm else '')
    occ = [s for s in SEATS if st[s] != 'empty']
    roles = ''.join({'human': 'P', 'dummy': 'D', 'object': 'C'}[st[s]] for s in occ)
    tail = '_mozgas' if beh == 'dynamic' else ''
    return f"c{sid:02d}_{roles}-{'_AND_'.join(occ)}_E0_AC0_0{tail}" if occ else f'c{sid:02d}_0_E0_AC0_0'


def scenario_id(name, camp):
    """Mint az aggregated_dataset_extractor.py: 2026_09 -> az első mező kötőjelek helyett aláhúzással, 2026_07 -> cNN."""
    return name.split('_')[0].replace('-', '_') if camp == '2026_09' else name.split('_')[0].lower()


def make(out_dir, windows_per_rec=4, seed=0):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for camp, st, beh, bpm, sid in scenarios():
        name = name_of(camp, st, beh, bpm, sid)
        n_h = sum(v == 'human' for v in st.values())
        n_o = sum(v in ('dummy', 'object') for v in st.values())
        for wi in range(windows_per_rec):
            fn = f'{name}_win_{wi:03d}.npz'
            np.savez_compressed(os.path.join(out_dir, fn), **window(st, rng))
            rows.append({'Filename': fn, 'Recording': name, 'Win_Idx': wi, 'Start_Frame': 2 + 40 * wi,
                         'Frames': 80, 'T_Start_s': 0.2 + 4 * wi, 'N_Bad_Frames': 0, 'Frame_Period_s': 0.1,
                         **{f'Seat_{s}': st[s] for s in SEATS},
                         **{f'Live_{s}': int(st[s] == 'human') for s in SEATS},
                         'N_Human': n_h, 'N_Object': n_o,
                         'Scene_Class': 'Living' if n_h else ('Object' if n_o else 'Empty'),
                         'Dataset': camp, 'Scenario_ID': scenario_id(name, camp), 'Vehicle': 'prius', 'Behaviour': beh,
                         'Outside': 'out-none', 'Window': 'closed', 'Engine': 0, 'AC': 0, 'Door': 0,
                         'BPM': bpm or '', 'Scenario_Note': '' if camp == '2026_09' else 'Standard', 'Label_Uncertain': 0, 'Label_Issues': '',
                         'Label_Corrected': '',
                         # az extraktor újabb változata (felvétel-időbélyeg és mérési nap)
                         'Timestamp': 1783424650.0 + 600 * sid if camp == '2026_09' else np.nan,
                         'Session': '2026-09-09' if camp == '2026_09' else '2026_07',
                         'Local_Time': f'{10 + sid // 6:02d}:{(sid * 7) % 60:02d}:00' if camp == '2026_09' else ''})
    df = pd.DataFrame(rows)
    # a valódi labels_windows.csv oszlopsorrendje (37 oszlop)
    df = df[REAL_COLUMNS]
    df.to_csv(os.path.join(out_dir, 'labels_windows.csv'), index=False)
    return out_dir


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--windows-per-rec', type=int, default=4)
    a = ap.parse_args()
    make(a.out, a.windows_per_rec)
    print(f'[+] {a.out}')