#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
aggregated_dataset_extractor.py – egységes nyers ADC -> feature kinyerő a Zala CPD adathalmazokhoz
================================================================================

Két adathalmazt hoz közös formátumra, hogy a modellnek ne kelljen foglalkoznia a különbségekkel:

  A) 2026_07 kampány (33 mérés) – régi mappanév:
       c06_P-RL_E0_AC0_0            P=utas, D=dummy, C=üres gyerekülés
  B) 2026_09 kampány (75 mérés) – új mappanév:
       2-1-1-3_prius_E_E_H_E_E_static_out-none_close_16
       üléskódok pozíció szerint: D, FP, RL, RC, RR;  E=üres, H=ember, D=dummy, O=tárgy

Közös kimenet (mindkét kampányra ugyanaz):
  <OUT>/<mérés>_win_XXX.npz   ablakonkénti feature-ök (kulcsok lent)
  <OUT>/labels_windows.csv    ablakonkénti címkék + metaadat
  <OUT>/recordings.csv        mérésenkénti összefoglaló
  <OUT>/meta.json             radar- és feldolgozási paraméterek, ülésrend

Az ülésrend mindenhol ugyanez: D, FP, RL, RC, RR.
Figyelem: a régi zone_map.npz a [D, FP, RR, RC, RL] sorrenddel készült, ezért az egyesített
adathalmaz után a zónakalibrációt újra kell futtatni. A meta.json 'seats' mezője a mérvadó.

Használat:
  python aggregated_dataset_extractor.py --raw "<...>/Raw dataset" --raw "<...>/Raw dataset 2026_09" \
                          --out "<...>/Processed_aggregated_dataset"
                        --out "<...>/Processed unified"
  python aggregated_dataset_extractor.py --raw ... --out ... --only 2-1-1      # részhalmaz újrafuttatása
  python aggregated_dataset_extractor.py --out ... --labels-only               # csak a CSV-k újraírása
"""
import os
import re
import csv
import json
import argparse
import traceback
import datetime as dt
import numpy as np
import pandas as pd

TZ = dt.timezone(dt.timedelta(hours=2))

# --- hardver: AWRL6844EVM (a 2026_07 adathalmaz nyers fájljából ellenőrizve) ---
NUM_RX, NUM_TX = 4, 4
ADC_SAMPLES = 256
CHIRPS_PER_FRAME = 16
SAMPLES_PER_FRAME = ADC_SAMPLES * NUM_RX * NUM_TX * CHIRPS_PER_FRAME     # 65536
TX_SIGN = np.array([1, -1, 1, -1], dtype=np.float32)      # SWRU630B Table 3-1 (Device+EVM)
TX_POS = [(0, 0), (0, 2), (2, 2), (2, 0)]                 # 4x4 virtuális rács (sor=eleváció)
RX_POS = [(0, 0), (0, 1), (1, 1), (1, 0)]
FLIP_AZ = False
FLIP_EL = False
FRAME_PERIOD_S = 0.100                                    # a BPM-címkés felvételekből ellenőrizve

# --- feldolgozás ---
FRAMES_PER_WINDOW = 80
STEP_SIZE = 40
RANGE_MIN_BIN, RANGE_MAX_BIN = 4, 28      # a zónatérkép szerint a kabin az 5-15. bin között van
N_AZ, N_EL = 16, 8
RESP_BAND_BPM = (6, 54)
SKIP_FIRST_FRAMES = 2
MAX_REPAIR_RUN = 2
SAVE_RECORDING_CUBE = False               # 108 mérésnél ez sok helyet vinne; igény szerint True

# --- közös címkeséma ---
SEATS = ['D', 'FP', 'RL', 'RC', 'RR']     # kanonikus sorrend
EMPTY, HUMAN, DUMMY, OBJECT, CHILD_SEAT = 'empty', 'human', 'dummy', 'object', 'child_seat'
NONLIVING = (DUMMY, OBJECT, CHILD_SEAT)

# --- A) régi (2026_07) mappanév
OLD_RE = re.compile(r'^(?P<id>c\d+)_(?P<occ>.+?)_(?P<eng>E[01])_(?P<ac>AC[01])_(?P<door>\d+)'
                    r'(?:_(?P<scen>.+))?$', re.IGNORECASE)
OLD_ROLES = {'P': HUMAN, 'D': DUMMY, 'C': CHILD_SEAT}
OLD_SEAT_ORDER = ['D', 'FP', 'RR', 'RC', 'RL']            # a régi Z1..Z5 sorrend (csak hivatkozásnak)

# --- B) új (2026_09) mappanév
NEW_RE = re.compile(r'^(?P<sid>\d+(?:-\d+)+)_(?P<veh>[A-Za-z0-9]+)'
                    r'_(?P<D>[EHDO])_(?P<FP>[EHDO])_(?P<RL>[EHDO])_(?P<RC>[EHDO])_(?P<RR>[EHDO])'
                    r'_(?P<beh>[a-z]+)_(?P<out>out-[a-z]+)_(?P<win>[a-z]+)(?:_(?P<bpm>\d+))?$',
                    re.IGNORECASE)
NEW_CODES = {'E': EMPTY, 'H': HUMAN, 'D': DUMMY, 'O': OBJECT}


def _finish(seats, extra):
    n_human = sum(1 for v in seats.values() if v == HUMAN)
    n_obj = sum(1 for v in seats.values() if v in NONLIVING)
    return {
        **{f'Seat_{s}': seats[s] for s in SEATS},
        **{f'Live_{s}': int(seats[s] == HUMAN) for s in SEATS},
        'N_Human': n_human, 'N_Object': n_obj,
        'Scene_Class': 'Living' if n_human else ('Object' if n_obj else 'Empty'),
        **extra,
    }


def parse_old(name):
    """2026_07: c06_P-RL_E0_AC0_0 ; PD-RC_AND_RR = utas RC-n, dummy RR-en."""
    fn = re.sub(r'(?<=_)EO(?=_)', 'E0', name.strip(), flags=re.IGNORECASE)
    fn = re.sub(r'(?<=_)ACO(?=_)', 'AC0', fn, flags=re.IGNORECASE)
    m = OLD_RE.match(fn)
    if not m:
        return None
    occ = m.group('occ').upper()
    seats = {s: EMPTY for s in SEATS}
    issues = []
    if occ != '0':
        roles, seat_part = occ.split('-', 1) if '-' in occ else ('P', occ)
        seat_list = [s for s in re.split(r'_AND_|_', seat_part) if s]
        role_seq = roles * len(seat_list) if len(roles) == 1 else roles
        if len(role_seq) != len(seat_list):
            issues.append(f'szerep/ülés eltérés: {occ}')
            role_seq = (roles + roles[-1] * len(seat_list))[:len(seat_list)]
        for r, st in zip(role_seq, seat_list):
            if st in SEATS and r in OLD_ROLES:
                seats[st] = OLD_ROLES[r]
            else:
                issues.append(f'ismeretlen: {r}-{st}')
    scen = (m.group('scen') or '').strip()
    door = int(m.group('door'))
    n_human = sum(1 for v in seats.values() if v == HUMAN)
    return _finish(seats, {
        'Dataset': '2026_07', 'Scenario_ID': m.group('id').lower(), 'Vehicle': 'prius',
        'Behaviour': 'dynamic' if 'mozgas' in scen.lower() else 'static',
        'Outside': 'out-none', 'Window': 'closed',
        'Engine': int(m.group('eng')[1]), 'AC': int(m.group('ac')[2]), 'Door': door,
        'BPM': int(scen) if scen.isdigit() else '',
        'Scenario_Note': scen or 'Standard',
        # be-/kiszállás közben az ablakcímke bizonytalan (nincs eseményidő)
        'Label_Uncertain': int((door == 10 and n_human > 0) or bool(issues)),
        'Label_Issues': '; '.join(issues),
    })


def parse_new(name):
    """2026_09: 2-1-1-3_prius_E_E_H_E_E_static_out-none_close_16"""
    m = NEW_RE.match(name.strip())
    if not m:
        return None
    g = m.groupdict()
    seats = {s: NEW_CODES[g[s].upper()] for s in SEATS}
    return _finish(seats, {
        'Dataset': '2026_09', 'Scenario_ID': g['sid'].replace('-', '_'), 'Vehicle': g['veh'].lower(),
        'Behaviour': g['beh'].lower(), 'Outside': g['out'].lower(),
        'Window': 'closed' if g['win'].lower().startswith('clos') else g['win'].lower(),
        'Engine': 0, 'AC': 0, 'Door': 0,
        'BPM': int(g['bpm']) if g['bpm'] else '',
        'Scenario_Note': '', 'Label_Uncertain': 0, 'Label_Issues': '',
    })


def parse_recording_name(name):
    lab = parse_new(name) or parse_old(name)
    if lab is not None:
        # a 'Label_Corrected' oszlop a CSV-séma része marad (a label_parser_zala.py fejlécellenőrzése
        # is számít rá), csak mindig üres, mióta kivettük a kézi címkejavítást.
        lab['Label_Corrected'] = ''
    return lab


# --- időbélyeg ---
TS_PATTERNS = ('timestamp', 'time_stamp', 'starttime', 'start_time')


def read_timestamp(folder):
    for root, _, files in os.walk(folder):
        for fn in sorted(files):
            b = re.sub(r'[\s_\-()\[\]0-9]+$', '', os.path.splitext(fn)[0].lower())
            if b not in TS_PATTERNS:
                continue
            try:
                with open(os.path.join(root, fn), errors='ignore') as f:
                    txt = f.read()
            except OSError:
                continue
            for tok in re.findall(r'\d{9,10}(?:\.\d+)?', txt):
                if 1e9 < float(tok) < 4e9:
                    return float(tok)
    return None


def find_data_file(folder):
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower() in ('data.txt', 'adc_data.txt', 'adcdata.txt'):
                return os.path.join(root, f)
    return None


# --- DSP ---
GRID_ROWS = np.array([t[0] + r[0] for t in TX_POS for r in RX_POS])
GRID_COLS = np.array([t[1] + r[1] for t in TX_POS for r in RX_POS])


def read_raw(path):
    df = pd.read_csv(path, header=None, dtype=np.float32)
    raw = df.values.ravel()
    del df
    return raw[~np.isnan(raw)]


def range_process_recording(raw, n_frames):
    """Frame-enként: DC-eltávolítás, Hann, range FFT, TX előjel, loop-átlag (zero-Doppler)."""
    n_range = RANGE_MAX_BIN - RANGE_MIN_BIN
    rv = np.zeros((n_frames, n_range, NUM_TX * NUM_RX), dtype=np.complex64)
    win = np.hanning(ADC_SAMPLES).astype(np.float32)
    for f0 in range(0, n_frames, 50):
        f1 = min(n_frames, f0 + 50)
        x = raw[f0 * SAMPLES_PER_FRAME:f1 * SAMPLES_PER_FRAME]
        x = x.reshape(f1 - f0, CHIRPS_PER_FRAME, NUM_TX, NUM_RX, ADC_SAMPLES)
        x = (x - x.mean(axis=-1, keepdims=True)) * win
        X = np.fft.rfft(x, axis=-1)[..., RANGE_MIN_BIN:RANGE_MAX_BIN]
        X = (X * TX_SIGN[None, None, :, None, None]).mean(axis=1)          # (f, TX, RX, R)
        rv[f0:f1] = X.reshape(f1 - f0, NUM_TX * NUM_RX, n_range).transpose(0, 2, 1)
    return rv


def find_bad_frames(rv):
    """Rögzítési glitch-ek: robusztus energia-z-score + izolált dekorreláció."""
    F = rv.shape[0]
    flat = rv.reshape(F, -1)
    nrm = np.linalg.norm(flat, axis=1) + 1e-12
    loge = 20 * np.log10(nrm)
    med = np.median(loge)
    mad = 1.4826 * np.median(np.abs(loge - med)) + 1e-6
    bad = np.abs(loge - med) / mad > 8.0
    idx = np.arange(1, F - 1)

    def corr(a, b):
        return np.abs(np.sum(flat[a] * np.conj(flat[b]), axis=1)) / (nrm[a] * nrm[b])
    bad[idx] |= (corr(idx, idx - 1) < 0.8) & (corr(idx, idx + 1) < 0.8) & (corr(idx - 1, idx + 1) > 0.9)
    bad[:SKIP_FIRST_FRAMES] = True
    return bad


def repair_frames(rv, bad):
    """Csak a rövid glitcheket interpoláljuk, a hosszabb anomália valós esemény (pl. ajtócsukás)."""
    bad = bad.copy()
    t = SKIP_FIRST_FRAMES
    while t < len(bad):
        if bad[t]:
            e = t
            while e + 1 < len(bad) and bad[e + 1]:
                e += 1
            if e - t + 1 > MAX_REPAIR_RUN:
                bad[t:e + 1] = False
            t = e + 1
        else:
            t += 1
    good = np.where(~bad)[0]
    for t in np.where(bad)[0]:
        p, n = good[good < t], good[good > t]
        if len(p) and len(n):
            w = (t - p[-1]) / (n[0] - p[-1])
            rv[t] = (1 - w) * rv[p[-1]] + w * rv[n[0]]
        elif len(n):
            rv[t] = rv[n[0]]
        elif len(p):
            rv[t] = rv[p[-1]]
    return rv, bad


def beamform(rv_w):
    """(T, R, 16) -> (T, R, EL, AZ): 2D FFT a 4x4-es virtuális rácson."""
    grid = np.zeros(rv_w.shape[:-1] + (4, 4), dtype=np.complex64)
    grid[..., GRID_ROWS, GRID_COLS] = rv_w
    Y = np.fft.fftshift(np.fft.fft2(grid, s=(N_EL, N_AZ), axes=(-2, -1)), axes=(-2, -1))
    if FLIP_EL:
        Y = Y[..., ::-1, :]
    if FLIP_AZ:
        Y = Y[..., :, ::-1]
    return Y.astype(np.complex64)


def to_db(x):
    return (10 * np.log10(np.maximum(x, 1e-12))).astype(np.float32)


def respiration_maps(X, frame_period_s):
    T = X.shape[0]
    nfft = 256
    lo = RESP_BAND_BPM[0] / 60 * frame_period_s
    hi = RESP_BAND_BPM[1] / 60 * frame_period_s
    D = (X - X.mean(axis=0, keepdims=True)) * np.hanning(T).astype(np.float32)[:, None, None, None]
    S = np.abs(np.fft.fft(D, n=nfft, axis=0)) ** 2
    fa = np.abs(np.fft.fftfreq(nfft))
    resp_power = to_db(S[(fa >= lo) & (fa <= hi)].sum(axis=0) / nfft)
    dphi = np.angle(X[1:] * np.conj(X[:-1]))
    dphi = (dphi - dphi.mean(axis=0)) * np.hanning(T - 1).astype(np.float32)[:, None, None, None]
    Sp = np.abs(np.fft.rfft(dphi, n=nfft, axis=0)) ** 2
    f = np.fft.rfftfreq(nfft)
    ratio = Sp[(f >= lo) & (f <= hi)].sum(axis=0) / (Sp[f >= 0.005].sum(axis=0) + 1e-12)
    return resp_power, ratio.astype(np.float32)


def window_features(rv_w, frame_period_s):
    """A statikus hátteret frame-ek között vonjuk ki: a lélegző ember megmarad, az ülés/tárgy eltűnik."""
    X = beamform(rv_w)
    p_static = np.abs(X) ** 2
    p_dyn = np.abs(X - X.mean(axis=0, keepdims=True)) ** 2
    resp_power, resp_ratio = respiration_maps(X, frame_period_s)
    f16 = np.float16
    return {
        'spatial': to_db(p_dyn.sum(axis=2)).astype(f16),            # (T, R, AZ)
        'spatial_el': to_db(p_dyn.sum(axis=3)).astype(f16),         # (T, R, EL)
        'spatial_static': to_db(p_static.sum(axis=2)).astype(f16),  # (T, R, AZ)
        'liveness': to_db(p_dyn.sum(axis=(2, 3))).astype(f16),      # (T, R)
        'resp_power': resp_power.astype(f16),                       # (R, EL, AZ)
        'resp_ratio': resp_ratio.astype(f16),                       # (R, EL, AZ)
    }


# --- frame-periódus ellenőrzése a BPM-címkés felvételekből ---
def dominant_cycles_per_frame(rv):
    X = beamform(rv[SKIP_FIRST_FRAMES:])
    dyn = (np.abs(X - X.mean(axis=0)) ** 2).mean(axis=0)
    cell = np.unravel_index(np.argmax(dyn), dyn.shape)
    ph = np.unwrap(np.angle(X[(slice(None),) + cell]))
    t = np.arange(len(ph))
    ph = ph - np.polyval(np.polyfit(t, ph, 1), t)
    S = np.abs(np.fft.rfft(ph * np.hanning(len(ph)), n=8192)) ** 2
    f = np.fft.rfftfreq(8192)
    band = (f > 0.004) & (f < 0.3)
    return float(f[band][np.argmax(S[band])])


# --- probe: a feltételezett radarparaméterek ellenőrzése a nyers adatból ---
def probe_many(path, n_files=5):
    """Ha a bemenet mappa, több mérésből átlagolja a geometria-pontszámokat.

    Egyetlen felvételből a rács-konzisztencia zajos, mert a jelenet (hol ülnek, milyen tárgyak
    vannak) befolyásolja. Több mérés átlagából már megbízhatóan látszik, változott-e a csatornasorrend.
    """
    if os.path.isfile(path):
        return probe(path)
    files = []
    for d in sorted(os.listdir(path)):
        dp = find_data_file(os.path.join(path, d))
        if dp:
            files.append((d, dp))
        if len(files) >= n_files:
            break
    if not files:
        print(f'[probe] nincs adatfájl itt: {path}')
        return
    print(f'[probe] {len(files)} mérés átlagolása: {path}\n')
    agg = {}
    for name, dp in files:
        print(f'  --- {name[:60]}')
        res = probe(dp, quiet=True)
        if not res:
            continue
        for sc, tp, rp, sg in res:
            agg.setdefault((tp, rp, sg), []).append(sc)
    rank = sorted(((float(np.mean(v)), k) for k, v in agg.items()), reverse=True)
    print(f'\n  === ÖSSZESÍTETT geometria-rangsor ({len(files)} mérés átlaga) ===')
    for sc, (tp, rp, sg) in rank[:5]:
        print(f'     {sc:.4f}  TX={tp} RX={rp} sign={sg}')
    cur_key = (tuple(TX_POS), tuple(RX_POS), tuple(int(v) for v in TX_SIGN))
    cur = [(sc, k) for sc, k in rank if k == cur_key]
    if cur:
        pos = [k for _, k in rank].index(cur_key) + 1
        print(f'     jelenlegi: {cur[0][0]:.4f} (helyezés {pos}/{len(rank)}, '
              f'a legjobb {rank[0][0]:.4f})')
        if cur[0][0] < 0.95 * rank[0][0]:
            best_tp, best_rp, best_sg = rank[0][1]
            print('\n     [!] A jelenlegi beállítás következetesen rosszabb. Javasolt csere:')
            print(f'         TX_POS  = {list(best_tp)}')
            print(f'         RX_POS  = {list(best_rp)}')
            print(f'         TX_SIGN = np.array({list(best_sg)}, dtype=np.float32)')
            if tuple(best_tp) == tuple(TX_POS) and tuple(best_sg) == cur_key[2]:
                print('         (csak az RX-sorrend tér el – a fizikai elrendezés ugyanaz,')
                print('          valószínűleg a csatornaindexelés tolódott el)')
        else:
            print('     [+] a jelenlegi beállítás rendben')


def probe(data_path, n_frames=24, quiet=False):
    import itertools
    if not quiet:
        print(f'[probe] {data_path}\n')
    raw = read_raw(data_path)
    n = len(raw)
    p999 = float(np.percentile(np.abs(raw), 99.9))
    n_ext = int((np.abs(raw) > 30000).sum())
    if quiet:
        _p = lambda *a, **k: None
    else:
        _p = print
    _p(f'  értékek száma  : {n:,}')
    _p(f'  amplitúdó      : {raw.min():.0f} .. {raw.max():.0f}  '
          f'(a jel 99,9%-a |x| < {p999:.0f})')
    if p999 > 20000:
        _p('     [!] VALÓDI SZATURÁCIÓ: a jel zöme is a határ közelében van.')
    elif n_ext:
        _p(f'     {n_ext} szélsőérték ({100 * n_ext / n:.4f}%) – sérült frame-ek, '
              f'a feldolgozás kijavítja őket.')
    _p(f'  feltételezett frame: {SAMPLES_PER_FRAME} minta -> {n // SAMPLES_PER_FRAME} frame, '
          f'maradék {n % SAMPLES_PER_FRAME}')
    _p('  (a maradék gyenge jelzés: minden szóba jöhető frame-méret kettő hatványa,\n'
          '   ezért hibás feltételezésnél is 0 lehet)\n')

    # --- 1. ADC-mintaszám: a helyes S mellett az i. és az (i+16). sor ugyanaz a virtuális
    #        csatorna a következő loopban, ezért nagyon hasonlók. Az S többszörösei is
    #        illeszkednek, ezért a legkisebb koherens értéket fogadjuk el.
    _p('  1) ADC-mintaszám (azonos csatorna koherenciája, 1,0 = tökéletes):')
    off = min(100 * SAMPLES_PER_FRAME, max(0, n - 64 * 1024 * 16))
    cand = []
    for S in (64, 128, 256, 512, 1024):
        need = 64 * S * 16
        if off + need > n:
            continue
        x = raw[off:off + need].reshape(-1, S)
        x = x - x.mean(1, keepdims=True)
        nr = np.linalg.norm(x, axis=1) + 1e-9
        c = np.mean([abs(np.dot(x[k], x[k + 16])) / (nr[k] * nr[k + 16]) for k in range(len(x) - 16)])
        cand.append((S, float(c)))
    if cand:
        top = max(c for _, c in cand)
        for S, c in cand:
            _p(f'     ADC={S:5d}  {c:.4f}' + ('   <- feltételezett' if S == ADC_SAMPLES else ''))
        pick = min(S for S, c in cand if c >= 0.99 * top)
        if pick != ADC_SAMPLES:
            _p(f'     [!] A legkisebb koherens érték {pick}, nem a feltételezett {ADC_SAMPLES}.')
            _p('         Állítsd át az ADC_SAMPLES-t, különben minden további lépés hibás lesz.')
        else:
            _p('     [+] egyezik a feltételezettel')

    # --- 2. antennageometria és TX-előjel: rács-konzisztencia.
    #        Ha a leképezés helyes, az azonos eltolású antennapárok korrelációja egy irányba mutat.
    F = min(n_frames, n // SAMPLES_PER_FRAME)
    x = raw[:F * SAMPLES_PER_FRAME].reshape(F, CHIRPS_PER_FRAME, NUM_TX, NUM_RX, ADC_SAMPLES)
    X = np.fft.rfft((x - x.mean(-1, keepdims=True)) * np.hanning(ADC_SAMPLES), axis=-1)
    rv = X.mean(axis=1).reshape(F, 16, -1)                     # (F, csatorna, range)
    pw = (np.abs(rv) ** 2).mean(axis=(0, 1))
    bins = np.argsort(pw[4:80])[-30:] + 4
    R = np.einsum('fir,fjr->rij', rv[:, :, bins], np.conj(rv[:, :, bins])) / F
    d = np.sqrt(np.real(np.einsum('rii->ri', R)))
    Rn = R / (d[:, :, None] * d[:, None, :] + 1e-12)

    def lag_score(tp, rp, sg):
        pos = np.array([(t[0] + r[0], t[1] + r[1]) for t in tp for r in rp])
        sv = np.repeat(np.asarray(sg, float), 4)
        Rs = Rn * np.outer(sv, sv)[None]
        lags = {}
        for a in range(16):
            for b in range(16):
                if a != b:
                    lags.setdefault(tuple(pos[a] - pos[b]), []).append((a, b))
        num = den = 0.0
        for pairs in lags.values():
            if len(pairs) < 2:
                continue
            v = Rs[:, [q[0] for q in pairs], [q[1] for q in pairs]]
            num += np.abs(v.sum(1)).sum()
            den += np.abs(v).sum(1).sum()
        return float(num / den) if den else 0.0

    signs = [(1, 1, 1, 1), (1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1)]
    out = []
    for tp in itertools.permutations(sorted(set(TX_POS))):
        for rp in itertools.permutations(sorted(set(RX_POS))):
            for sg in signs:
                out.append((lag_score(tp, rp, sg), tp, rp, sg))
    out.sort(key=lambda o: -o[0])
    _p('\n  2) Antennageometria + TX-előjel (rács-konzisztencia, nagyobb = jobb):')
    seen, shown = set(), 0
    for sc, tp, rp, sg in out:
        k = round(sc, 5)
        if k in seen:
            continue
        seen.add(k)
        _p(f'     {sc:.4f}  TX={tp} RX={rp} sign={sg}')
        shown += 1
        if shown >= 4:
            break
    cur = [o for o in out if o[1] == tuple(TX_POS) and o[2] == tuple(RX_POS)
           and o[3] == tuple(int(v) for v in TX_SIGN)]
    if cur:
        rank = out.index(cur[0]) + 1
        _p(f'     jelenlegi beállítás: {cur[0][0]:.4f} (helyezés {rank}/{len(out)})')
        _p('     (a tükrözött/transzponált változatok azonos pontot kapnak, ezért a helyezés'
              ' nem feltétlenül 1)')
        if cur[0][0] < 0.95 * out[0][0]:
            _p('     [!] Érdemben rosszabb a legjobbnál – változhatott az antennaelrendezés.')
        else:
            _p('     [+] a legjobbal egyenértékű')

    if quiet:
        return out
    print('\n  3) Chirp-szám (loop): az adatból nem határozható meg megbízhatóan, viszont kevésbé')
    _p('     kritikus: a TX/RX hozzárendelést NEM érinti, csak a frame-határokat, azaz a')
    _p('     tényleges képkockasebességet. Ezt a BPM-címkés felvételekből végzett frame-')
    _p('     periódus-kalibráció elnyeli; a kampányonkénti eltérés árulja el, ha baj van.\n')


# --- egy felvétel feldolgozása ---
def process_recording(folder, name, lab, frame_period_s, out_dir, rows, recs, overwrite):
    data_path = find_data_file(folder)
    if data_path is None:
        recs.append({'Recording': name, 'Status': 'NO_DATA', **lab})
        return
    first = os.path.join(out_dir, f'{name}_win_000.npz')
    if os.path.exists(first) and not overwrite:
        print(f'[=] {name}: kész, kihagyva')
        return 'skip'

    raw = read_raw(data_path)
    total = len(raw) // SAMPLES_PER_FRAME
    residual = len(raw) % SAMPLES_PER_FRAME
    if total < FRAMES_PER_WINDOW + SKIP_FIRST_FRAMES:
        recs.append({'Recording': name, 'N_Frames': total, 'Status': 'TOO_SHORT', **lab})
        return

    max_abs = float(np.abs(raw[:total * SAMPLES_PER_FRAME]).max())
    rv = range_process_recording(raw, total)
    del raw
    rv, bad = repair_frames(rv, find_bad_frames(rv))
    # radar-ujjlenyomat: a statikus range-profil alakja. Ha a chirp-paraméterek vagy a szenzor
    # pozíciója megváltozott, ez a profil eltolódik vagy átalakul a két kampány között.
    prof = (np.abs(rv) ** 2).mean(axis=(0, 2))
    prof_db = to_db(prof / prof.max())
    bad_idx = np.where(bad)[0]
    starts = list(range(SKIP_FIRST_FRAMES, total - FRAMES_PER_WINDOW + 1, STEP_SIZE))
    for wi, s in enumerate(starts):
        feats = window_features(rv[s:s + FRAMES_PER_WINDOW], frame_period_s)
        fname = f'{name}_win_{wi:03d}.npz'
        np.savez_compressed(os.path.join(out_dir, fname), **feats)
        rows.append({'Filename': fname, 'Recording': name, 'Win_Idx': wi, 'Start_Frame': s,
                     'Frames': FRAMES_PER_WINDOW,
                     'T_Start_s': round(s * frame_period_s, 2),
                     'N_Bad_Frames': int(bad[s:s + FRAMES_PER_WINDOW].sum()),
                     'Frame_Period_s': round(frame_period_s, 5), **lab})
    if SAVE_RECORDING_CUBE:
        os.makedirs(os.path.join(out_dir, '_recordings'), exist_ok=True)
        np.savez_compressed(os.path.join(out_dir, '_recordings', f'{name}.npz'), rv=rv, bad=bad)
    recs.append({'Recording': name, 'N_Frames': total, 'Residual': residual,
                 'Bad_Frames': ' '.join(map(str, bad_idx)), 'N_Windows': len(starts),
                 'Max_Abs_ADC': round(max_abs), 'Static_Peak_Bin': int(np.argmax(prof)) + RANGE_MIN_BIN,
                 'Range_Profile_dB': ' '.join(f'{v:.1f}' for v in prof_db),
                 'Status': 'OK', **lab})
    print(f'  {name[:52]:54s} {total:5d} frame  {len(starts):3d} ablak  '
          f'{lab["Scene_Class"]:7s} ember={lab["N_Human"]}'
          f'{"  hibás frame: " + str(len(bad_idx)) if len(bad_idx) else ""}'
          f'{"  [!] maradék " + str(residual) if residual else ""}')


def collect(raw_dirs):
    """Mérésmappák összegyűjtése minden megadott nyers könyvtárból."""
    found = []
    for rd in raw_dirs:
        if not os.path.isdir(rd):
            print(f'[!] nincs ilyen mappa: {rd}')
            continue
        for d in sorted(os.listdir(rd)):
            p = os.path.join(rd, d)
            if not os.path.isdir(p) or d.startswith('_'):
                continue
            lab = parse_recording_name(d)
            if lab is None:
                print(f'[!] {d}: a név egyik konvenciónak sem felel meg, kihagyva')
                continue
            ts = read_timestamp(p)
            lab['Timestamp'] = ts or ''
            lab['Session'] = dt.datetime.fromtimestamp(ts, TZ).strftime('%Y-%m-%d') if ts else lab['Dataset']
            lab['Local_Time'] = dt.datetime.fromtimestamp(ts, TZ).strftime('%H:%M:%S') if ts else ''
            found.append((p, d, lab))
    return found


def calibrate_frame_period(found):
    """A BPM-címkés felvételekből kampányonként ellenőrzi a frame-periódust.

    Azért kampányonként, mert ha a radar konfigurációja két mérés között megváltozott, a két
    becslés elválik, és ezt látni akarjuk, nem elfedni egy közös mediánnal.
    Visszaad: {kampány: frame_period_s}
    """
    per_ds = {}
    for ds in sorted({l['Dataset'] for _, _, l in found}):
        cand = [(p, n, l) for p, n, l in found
                if l['Dataset'] == ds and l['BPM'] not in ('', 0)
                and l['N_Human'] == 1 and l['Behaviour'] == 'static'][:6]
        if not cand:
            print(f'  [{ds}] nincs BPM-címkés, egyszemélyes, statikus felvétel -> '
                  f'marad {FRAME_PERIOD_S * 1000:.0f} ms')
            per_ds[ds] = FRAME_PERIOD_S
            continue
        est = []
        for p, n, l in cand:
            dp = find_data_file(p)
            if not dp:
                continue
            raw = read_raw(dp)
            total = min(len(raw) // SAMPLES_PER_FRAME, 600)
            if total < 100:
                continue
            rv = range_process_recording(raw, total)
            del raw
            rv, _ = repair_frames(rv, find_bad_frames(rv))
            tp = dominant_cycles_per_frame(rv) * 60 / l['BPM']
            est.append(tp)
            print(f'  [{ds}] {n[:44]:46s} {l["BPM"]:2d}/perc -> {tp * 1000:6.1f} ms')
        if not est:
            per_ds[ds] = FRAME_PERIOD_S
            continue
        med = float(np.median(est))
        spread = (max(est) - min(est)) / med
        print(f'  [{ds}] medián {med * 1000:.1f} ms (szórás {spread * 100:.0f}%)')
        if spread > 0.20 or not (0.05 <= med <= 0.5):
            print(f'  [!] [{ds}] nem konzisztens -> marad {FRAME_PERIOD_S * 1000:.0f} ms')
            med = FRAME_PERIOD_S
        per_ds[ds] = med
    vals = list(per_ds.values())
    if len(vals) > 1 and (max(vals) - min(vals)) / min(vals) > 0.05:
        print('\n  [!] A kampányok frame-periódusa ELTÉR: '
              + ', '.join(f'{k}={v * 1000:.1f} ms' for k, v in per_ds.items()))
        print('      A radar konfigurációja megváltozott. Kampányonként külön értékkel dolgozunk,')
        print('      de a range-skála is eltérhet -> a zónatérkép NEM közös! Lásd a záró ellenőrzést.')
    return per_ds


def write_outputs(out_dir, rows, recs, per_ds):
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, 'labels_windows.csv'), index=False)
    if recs:
        pd.DataFrame(recs).to_csv(os.path.join(out_dir, 'recordings.csv'), index=False)
    meta = {'seats': SEATS, 'occupant_types': [EMPTY, HUMAN, DUMMY, OBJECT, CHILD_SEAT],
            'frame_period_s': per_ds if isinstance(per_ds, dict) else {'all': per_ds}, 'frames_per_window': FRAMES_PER_WINDOW, 'step': STEP_SIZE,
            'range_bins': [RANGE_MIN_BIN, RANGE_MAX_BIN], 'n_az': N_AZ, 'n_el': N_EL,
            'tx_pos': TX_POS, 'rx_pos': RX_POS, 'tx_sign': TX_SIGN.tolist(),
            'flip_az': FLIP_AZ, 'flip_el': FLIP_EL,
            'note': 'A zone_map.npz-t ezzel az ülés-sorrenddel ÚJRA kell generálni.'}
    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)

def summarize(rows, recs):
    if not rows:
        return
    w = pd.DataFrame(rows)
    r = pd.DataFrame(recs)
    print(f'\n=== EGYESÍTETT ADATHALMAZ ===')
    print(f'{len(r)} mérés, {len(w)} ablak')
    print('\nkampányonként:')
    for ds, g in w.groupby('Dataset'):
        print(f'  {ds}: {g.Recording.nunique():3d} mérés, {len(g):4d} ablak, '
              f'{dict(g.Scene_Class.value_counts())}')
    print('\nülésenkénti ÉLŐ lefedettség (mérés / ablak):')
    for s in SEATS:
        sub = w[w[f'Live_{s}'] == 1]
        by = {ds: g.Recording.nunique() for ds, g in sub.groupby('Dataset')}
        print(f'  {s:3s} összesen {sub.Recording.nunique():3d} mérés / {len(sub):4d} ablak   {by}')
    print('\nülésenkénti NEM ÉLŐ (dummy/tárgy/gyerekülés) mérés:')
    for s in SEATS:
        sub = w[w[f'Seat_{s}'].isin(NONLIVING)]
        print(f'  {s:3s} {sub.Recording.nunique():3d} mérés / {len(sub):4d} ablak')
    print('\nmérési naponként (élő / nem élő mérés):')
    for ses, g in r.groupby('Session'):
        c = g.Scene_Class.value_counts()
        living, non = c.get('Living', 0), c.get('Object', 0) + c.get('Empty', 0)
        flag = '   <<< csak egyféle címke' if living == 0 or non == 0 else ''
        print(f'  {ses}: {len(g):3d} mérés  élő={living:3d} nem élő={non:3d}{flag}')
    unc = w[w.Label_Uncertain == 1].Recording.nunique()
    if unc:
        print(f'\nbizonytalan címkéjű mérés: {unc} (a tanításnál kizárandó)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', action='append', required=False, default=[],
                    help='nyers mérésmappa (többször megadható)')
    ap.add_argument('--out', default='.')
    ap.add_argument('--only', help='csak az ezt a szöveget tartalmazó mérések')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--labels-only', action='store_true', help='csak a CSV-ket írja újra')
    ap.add_argument('--no-calibrate', action='store_true')
    ap.add_argument('--probe', metavar='FÁJL_VAGY_MAPPA',
                    help='radarparaméterek ellenőrzése; mappa esetén több mérés átlagából dönt')
    ap.add_argument('--probe-n', type=int, default=5, help='hány mérést vizsgáljon a --probe')
    a = ap.parse_args()

    if a.probe:
        probe_many(a.probe, a.probe_n)
        return
    os.makedirs(a.out, exist_ok=True)
    found = collect(a.raw)
    if a.only:
        found = [f for f in found if a.only in f[1]]
    if not found:
        raise SystemExit('Nincs feldolgozandó mérés.')
    print(f'[*] {len(found)} mérés {len(a.raw)} nyers könyvtárból\n')

    datasets = sorted({l['Dataset'] for _, _, l in found})
    per_ds = {d: FRAME_PERIOD_S for d in datasets}
    if not a.no_calibrate and not a.labels_only:
        print('[*] frame-periódus ellenőrzése a BPM-címkés felvételekből...')
        per_ds = calibrate_frame_period(found)
    print('[*] frame-periódus kampányonként: '
          + ', '.join(f'{d}: {v * 1000:.1f} ms' for d, v in per_ds.items()) + '\n')

    rows, recs = [], []
    for p, name, lab in found:
        if a.labels_only:
            n = len([f for f in os.listdir(a.out) if f.startswith(name + '_win_')])
            for wi in range(n):
                rows.append({'Filename': f'{name}_win_{wi:03d}.npz', 'Recording': name, 'Win_Idx': wi,
                             'Frames': FRAMES_PER_WINDOW, 'N_Bad_Frames': 0, **lab})
            if n:
                recs.append({'Recording': name, 'N_Windows': n, 'Status': 'OK', **lab})
            continue
        try:
            process_recording(p, name, lab, per_ds.get(lab['Dataset'], FRAME_PERIOD_S),
                              a.out, rows, recs, a.overwrite)
        except Exception as e:
            print(f'  [!] {name}: {e}')
            traceback.print_exc()
            recs.append({'Recording': name, 'Status': f'ERROR: {e}', **lab})

    write_outputs(a.out, rows, recs, per_ds)
    summarize(rows, recs)
    print(f'\n[+] Kimenet: {a.out}')
    print('[+] Következő lépés: python calibrate_zones.py --npz-dir "%s"' % a.out)


if __name__ == '__main__':
    main()