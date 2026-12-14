"""
extract_pointcloud.py - az F ág bemenete: ritka pontfelhő a már kiszámolt térképekből (offline).

Nem a régi CFAR+RCS lánc, hanem CA-CFAR a meglévő ablak-npz-k beamformált térképén, így a sűrű
(D) és a ritka (F) reprezentáció ugyanabból az adatból, ugyanazon az ablakindexelésen és
ugyanazokkal a címkékkel készül.

Mit detektálunk és miért (a spatial és a resp_power közül az utóbbit):
  * Bemenet: ablakonként a resp_power (R=24, EL=8, AZ=16) légzéssáv-teljesítmény, dB -> lineáris.
    A CA-CFAR elevációnként, a range-azimut síkon fut.
  * Indoklás:
    1. A pontonkénti 5 jellemzőből az eleváció csak innen adódik közvetlenül: a spatial térkép
       (T, R, AZ) már az elevációra összegzett, abból a pont elevációja nem állítható vissza.
    2. A resp_power a légzéssávba eső dinamikus teljesítmény: a statikus visszaverődés (ülés,
       tárgy, bábu) már a kinyeréskor kiesett, így a CFAR a CPD szempontjából lényeges
       mikromozgás-csúcsokat tartja meg. Ez a klasszikus utastéri lánc (statikus clutter
       eltávolítás, majd CFAR) fizikai megfelelője.
    3. A resp_ratio ugyanazon a (R, EL, AZ) rácson van, így a pont 5. jellemzője cellapontosan
       kiolvasható, interpoláció nélkül.
  * Ára: a pontfelhő nem tartalmaz sebesség (Doppler) jellemzőt, mert a lánc zérus-Doppler
    kiemelésű; a D ág bemenetében sincs ilyen, így az összehasonlítás ebből a szempontból is tiszta.

CA-CFAR (rögzített, előre megadott paraméterek; semmilyen hangolás a címkéken vagy a teszt
foldokon, így a kinyerés szivárgásmentes és foldfüggetlen):
  védőcellák  range 1, azimut 1     tanulócellák  range 3, azimut 2   -> 9x7-es ablak, N = 54
  Pfa = 1e-3  ->  alpha = N (Pfa^(-1/N) - 1) = 7.37  (8.7 dB a becsült zajszint felett)
  A küszöb négyzetes (exponenciális) zajmodellre érvényes. A sávintegrált resp_power szórása
  ennél kisebb, ezért a valódi téves riasztási arány a névlegesnél alacsonyabb (konzervatív).
  Összevetésül: a mérési konfiguráció (adcRecord.cfg, cfarProcCfg) a radar saját CFAR-jára
  9,0 dB-es küszöböt ír elő, ami a fenti 8,7 dB-lel nagyságrendben egyezik.
  A széleken csak a rácson belüli tanulócellák számítanak, és az alpha a tényleges N-ből adódik.
A K = 64 legerősebb detekciót tartjuk meg (teljesítmény szerint csökkenő sorrend), kitöltéssel
és érvényességi maszkkal.

Pontonkénti jellemzők (fizikai egységben tárolva, a standardizálás a tanításkor, csak a tanító
foldból történik):
  0 távolság (m)  = (range-bin + RANGE_MIN_BIN) * range_res, range_res = 0.0916 m
                    (25 Msps, 160 MHz/us meredekség, 256 valós minta; a cfg alapján)
  1 azimut (fok)  = arcsin((k - AZ/2) / (AZ/2)), lambda/2 elemtávolságot feltételezve
  2 eleváció (fok)= arcsin((e - EL/2) / (EL/2))
  3 teljesítmény (dB) = a resp_power értéke a cellában
  4 resp_ratio    = a légzés-periodicitás a cellában

Kimenet: <out> (alapból <npz-dir>/pointcloud_k64.npz)
  filenames (N,), pts (N, K, 5) float32, idx (N, K, 3) int16 (r, e, a), valid (N, K) bool,
  n_det (N,) int32 (a CFAR detekciók száma a K-vágás előtt), params (JSON szöveg)
Ha a zone_map.npz megvan, mellé kerül az információvesztés-mérés a teljes zónatérképpel:
  <out-stem>_info_loss.csv  (az ágonkénti, foldonkénti maszkos változatot az exp_train írja)

Használat:
  python extract_pointcloud.py --npz-dir "<...>/Processed_aggregated_dataset"
  python extract_pointcloud.py --npz-dir ... --pfa 1e-4 --guard 1 1 --train 3 2 --k 64
"""
import os
import json
import argparse
import numpy as np
import pandas as pd

RANGE_MIN_BIN = 4                 # aggregated_dataset_extractor.py: RANGE_MIN_BIN
RANGE_RES_M = 0.0916              # m / range-bin
DEFAULT_PARAMS = dict(guard=(1, 1), train=(3, 2), pfa=1e-3, k=64, range_res=RANGE_RES_M,
                      range_min_bin=RANGE_MIN_BIN, source='resp_power', plane='range-azimuth per elevation')
FEATURE_NAMES = ['range_m', 'azimuth_deg', 'elevation_deg', 'power_db', 'resp_ratio']


def _box_sum(x, hr, ha):
    """Zéró-kitöltéses (2hr+1) x (2ha+1) dobozösszeg cellánként, kumulatív összeggel."""
    R, A = x.shape
    p = np.zeros((R + 2 * hr + 1, A + 2 * ha + 1), np.float64)
    p[hr + 1:hr + 1 + R, ha + 1:ha + 1 + A] = x
    c = p.cumsum(0).cumsum(1)
    H, W = 2 * hr + 1, 2 * ha + 1
    return c[H:H + R, W:W + A] - c[0:R, W:W + A] - c[H:H + R, 0:A] + c[0:R, 0:A]


def ca_cfar_2d(p_lin, guard=(1, 1), train=(3, 2), pfa=1e-3):
    """2D cellaátlagoló CFAR. p_lin: (R, A) lineáris teljesítmény.
    Visszaad: detekció-maszk (R, A), zajbecslés (R, A), alpha (R, A), tanulócellák száma (R, A)."""
    gr, ga = guard
    tr, ta = train
    outer_r, outer_a = gr + tr, ga + ta
    ones = np.ones_like(p_lin, dtype=np.float64)
    s_out, n_out = _box_sum(p_lin, outer_r, outer_a), _box_sum(ones, outer_r, outer_a)
    s_in, n_in = _box_sum(p_lin, gr, ga), _box_sum(ones, gr, ga)
    n_train = n_out - n_in
    noise = (s_out - s_in) / np.maximum(n_train, 1)
    alpha = n_train * (pfa ** (-1.0 / np.maximum(n_train, 1)) - 1.0)
    det = (p_lin > alpha * noise) & (n_train > 0)
    return det, noise, alpha, n_train


def angle_deg(k, n):
    s = np.clip((np.asarray(k, np.float64) - n / 2) / (n / 2), -1.0, 1.0)
    return np.degrees(np.arcsin(s))


def extract_window(resp_power_db, resp_ratio, params=DEFAULT_PARAMS):
    """(R, EL, AZ) térképek -> pontok (K, 5), indexek (K, 3), érvényesség (K,), n_det, összes detekció."""
    R, EL, AZ = resp_power_db.shape
    p_lin = 10.0 ** (resp_power_db.astype(np.float64) / 10.0)
    dets = []
    for e in range(EL):
        det, _, _, _ = ca_cfar_2d(p_lin[:, e, :], params['guard'], params['train'], params['pfa'])
        rr, aa = np.nonzero(det)
        dets += [(int(r), e, int(a)) for r, a in zip(rr, aa)]
    K = int(params['k'])
    pts = np.zeros((K, 5), np.float32)
    idx = np.zeros((K, 3), np.int16)
    valid = np.zeros(K, bool)
    all_idx = np.array(dets, np.int16).reshape(-1, 3)
    if len(dets):
        pw = resp_power_db[all_idx[:, 0], all_idx[:, 1], all_idx[:, 2]].astype(np.float32)
        order = np.argsort(-pw, kind='stable')
        all_idx = all_idx[order]
        keep = all_idx[:K]
        n = len(keep)
        r, e, a = keep[:, 0], keep[:, 1], keep[:, 2]
        pts[:n, 0] = (r + params['range_min_bin']) * params['range_res']
        pts[:n, 1] = angle_deg(a, AZ)
        pts[:n, 2] = angle_deg(e, EL)
        pts[:n, 3] = resp_power_db[r, e, a]
        pts[:n, 4] = resp_ratio[r, e, a]
        idx[:n] = keep
        valid[:n] = True
    return pts, idx, valid, len(dets), all_idx


def zone_of_points(idx, valid, masks):
    """Pontonként a legnagyobb maszksúlyú zóna (0..Z-1), -1 ha egyik maszkba sem esik / kitöltés.
    idx: (..., K, 3) [r, e, a]; masks: (Z, R, EL, AZ)."""
    R = masks.shape[1]
    r = np.clip(idx[..., 0].astype(np.int64), 0, R - 1)
    w = masks[:, r, idx[..., 1].astype(np.int64), idx[..., 2].astype(np.int64)]   # (Z, ..., K)
    w = np.moveaxis(w, 0, -1)                                                       # (..., K, Z)
    z = w.argmax(-1)
    inside = (w.max(-1) > 0) & valid & (idx[..., 0] >= 0) & (idx[..., 0] < R)
    return np.where(inside, z, -1).astype(np.int64)


def info_loss(df, idx, valid, masks, seats, all_dets=None):
    """Az élő foglaltságú ablakokon hány %-ban esik legalább egy CFAR-pont a foglalt zóna
    maszkjába (mask > 0). df sorai az idx/valid soraival egyeznek. Zónánként és összesítve."""
    rows, hit_all, n_all = [], 0, 0
    for zi, s in enumerate(seats):
        live = df[f'Live_{s}'].to_numpy() == 1
        m = masks[zi] > 0
        hits = []
        hits_all = []
        for i in np.where(live)[0]:
            v = valid[i]
            ii = idx[i][v].astype(np.int64)
            hits.append(bool(m[ii[:, 0], ii[:, 1], ii[:, 2]].any()) if len(ii) else False)
            if all_dets is not None:
                aa = all_dets[i].astype(np.int64)
                hits_all.append(bool(m[aa[:, 0], aa[:, 1], aa[:, 2]].any()) if len(aa) else False)
        n = len(hits)
        rows.append({'zone': s, 'n_live_windows': n,
                     'frac_with_point_in_zone': float(np.mean(hits)) if n else float('nan'),
                     **({'frac_with_any_detection_in_zone': float(np.mean(hits_all)) if n else float('nan')}
                        if all_dets is not None else {})})
        hit_all += int(np.sum(hits))
        n_all += n
    rows.append({'zone': 'all', 'n_live_windows': n_all,
                 'frac_with_point_in_zone': hit_all / n_all if n_all else float('nan')})
    return pd.DataFrame(rows)


def load_store(path):
    with np.load(path, allow_pickle=False) as d:
        out = {k: d[k] for k in d.files}
    out['params'] = json.loads(str(out['params']))
    out['index'] = {str(f): i for i, f in enumerate(out['filenames'])}
    return out


def extract_all(npz_dir, labels_csv=None, out=None, zone_map=None, **overrides):
    """A teljes kinyerés (a CLI és a run_experiments.py is ezt hívja). Visszaadja a kimenet útját."""
    params = dict(DEFAULT_PARAMS, **overrides)
    params['guard'], params['train'] = tuple(params['guard']), tuple(params['train'])
    params['feature_names'] = FEATURE_NAMES
    csv = labels_csv or os.path.join(npz_dir, 'labels_windows.csv')
    df = pd.read_csv(csv)
    K = int(params['k'])
    out = out or os.path.join(npz_dir, f'pointcloud_k{K}.npz')
    N = len(df)
    pts = np.zeros((N, K, 5), np.float32)
    idx = np.zeros((N, K, 3), np.int16)
    valid = np.zeros((N, K), bool)
    n_det = np.zeros(N, np.int32)
    all_dets, missing = [], 0
    for i, f in enumerate(df['Filename']):
        p = os.path.join(npz_dir, f)
        if not os.path.exists(p):
            missing += 1
            all_dets.append(np.zeros((0, 3), np.int16))
            continue
        with np.load(p) as d:
            rp, rr = d['resp_power'].astype(np.float32), d['resp_ratio'].astype(np.float32)
        pts[i], idx[i], valid[i], n_det[i], ad = extract_window(rp, rr, params)
        all_dets.append(ad)
        if (i + 1) % 200 == 0:
            print(f'  {i + 1}/{N} ablak')
    np.savez_compressed(out, filenames=df['Filename'].to_numpy().astype(str), pts=pts, idx=idx,
                        valid=valid, n_det=n_det, params=json.dumps(params))
    nv = valid.sum(1)
    print(f'[+] {out}: {N} ablak ({missing} hiányzó npz), K={K}')
    print(f'    pontszám ablakonként (K-vágás után): átlag {nv.mean():.1f}, medián {np.median(nv):.0f}, '
          f'min {nv.min()}, max {nv.max()} | CFAR detekció a vágás előtt: átlag {n_det.mean():.1f}, '
          f'a K-t meghaladó ablakok aránya {np.mean(n_det > K):.1%}')
    print(f'    üres pontfelhő: {np.mean(nv == 0):.1%} | jelenetosztályonként átlagos pontszám: '
          f'{df.assign(n=nv).groupby("Scene_Class")["n"].mean().round(1).to_dict()}')
    zm = zone_map or os.path.join(npz_dir, 'zone_map.npz')
    if os.path.exists(zm):
        z = np.load(zm)
        seats = [str(s) for s in z['seats']] if 'seats' in z.files else ['D', 'FP', 'RL', 'RC', 'RR']
        il = info_loss(df, idx, valid, z['masks'], seats, all_dets)
        p = os.path.splitext(out)[0] + '_info_loss.csv'
        il.to_csv(p, index=False)
        print(f'[+] információvesztés (teljes zónatérkép, minden ablak): {p}')
        print(il.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz-dir', required=True)
    ap.add_argument('--labels-csv', default=None, help='alapból <npz-dir>/labels_windows.csv')
    ap.add_argument('--out', default=None, help='alapból <npz-dir>/pointcloud_k<K>.npz')
    ap.add_argument('--zone-map', default=None, help='alapból <npz-dir>/zone_map.npz (csak a 4.7 méréshez)')
    ap.add_argument('--guard', type=int, nargs=2, default=list(DEFAULT_PARAMS['guard']), metavar=('R', 'AZ'))
    ap.add_argument('--train', type=int, nargs=2, default=list(DEFAULT_PARAMS['train']), metavar=('R', 'AZ'))
    ap.add_argument('--pfa', type=float, default=DEFAULT_PARAMS['pfa'])
    ap.add_argument('--k', type=int, default=DEFAULT_PARAMS['k'])
    ap.add_argument('--range-res', type=float, default=DEFAULT_PARAMS['range_res'])
    a = ap.parse_args()

    extract_all(a.npz_dir, a.labels_csv, a.out, a.zone_map, guard=tuple(a.guard), train=tuple(a.train),
                pfa=a.pfa, k=a.k, range_res=a.range_res)


if __name__ == '__main__':
    main()
