"""
calibrate_zones.py – zónatérkép (ROI maszkok) előállítása egyszemélyes, statikus felvételekből.

Elv: az egyszemélyes, nyugodt (static) felvételekben egy felnőtt ül egy ismert ülésen. A légzés-
teljesítmény (resp_power) térkép ilyenkor ott emelkedik ki, ahol az illető ül. Az üres és tárgyas
felvételekből képzett alapvonalat kivonva minden üléshez kapunk egy (R, EL, AZ) bizonyíték-térképet.

Kimenet:
  zone_map.npz : masks (5, R, EL, AZ) float32 súlyok, seats, evidence_*, baseline
  zone_map.png : ellenőrző ábra, ebből kell eldönteni az orientációt (lásd az [orientáció] blokkot)

Használat:
  python calibrate_zones.py --npz-dir "<...>/Processed_aggregated_dataset"
"""
import os
import argparse
import numpy as np
import pandas as pd

try:
    from scipy import ndimage
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

from label_parser_zala import SEATS, load_window_labels, DUMMY
from datahandler import load_npz

EVID_KEYS = ['resp_power', 'spatial_static']
# Az ülések fizikai elrendezése a kabinban (az orientáció ellenőrzéséhez):
#   elöl: D (vezető) és FP (utas), hátul: RL, RC, RR.
FRONT_SEATS, REAR_SEATS = ['D', 'FP'], ['RL', 'RC', 'RR']
LEFT_SEATS, RIGHT_SEATS = ['D', 'RL'], ['FP', 'RR']


def recording_evidence(df, rec, npz_dir, keys=EVID_KEYS):
    """Egy felvétel ablakainak átlagos térképe kulcsonként."""
    files = df[df['Recording'] == rec]['Filename'].tolist()
    acc = None
    for f in files:
        d = load_npz(os.path.join(npz_dir, f), keys)
        # spatial_static (T, R, AZ) -> időátlag, majd EL tengely hozzáadása a broadcasthoz
        cur = {'resp_power': d['resp_power'],
               'static_ram': d['spatial_static'].mean(0)}
        acc = cur if acc is None else {k: acc[k] + v for k, v in cur.items()}
    return {k: v / len(files) for k, v in acc.items()}


def select_candidates(use, s):
    """
    Egyszemélyes, statikus, biztos címkéjű felvételek egy adott zónára, kampánytól függetlenül.

    Korábban itt egy 'Meas_ID' in ['c06','c07','c09'] szűrés volt, ami a régi (2026_07) kampány
    mérésazonosítóira épült. Az új (2026_09) kampány felvételei soha nem illeszkedtek erre a
    listára, a len(cand)==0 fallback viszont sosem lépett életbe, mert a régi kampányban minden
    zónára volt legalább egy c06-os egyszemélyes felvétel. Így a kalibráció csendben mindig csak
    1-2 régi felvételre épült, és az új kampány 10-12 egyszemélyes felvétele zónánként kimaradt.
    Valószínűleg ez okozta a D/FP zónák kétpúpú és az RC zóna szétterülő bizonyíték-térképét
    (egyetlen zajos felvétel nem simul ki átlagolással). A 'Behaviour'=='static' feltétel mindkét
    kampány sémájában értelmes, és azt fejezi ki, amit a kalibráció megkövetel: nyugodtan ül valaki.
    """
    base = (use[f'Live_{s}'] == 1) & (use['N_Human'] == 1) & (use['Label_Uncertain'] == 0)
    cand_new = use[base & (use['Behaviour'] == 'static')]['Recording'].unique()
    if 'Meas_ID' in use.columns:
        cand_old = use[base & (use['Meas_ID'].isin(['c06', 'c07', 'c09']))]['Recording'].unique()
        if set(cand_old) != set(cand_new):
            print(f'   [{s}] diagnosztika: a régi Meas_ID-szűrő {len(cand_old)}, az új '
                  f'Behaviour=static szűrő {len(cand_new)} felvételt adna')
    cand = cand_new
    if len(cand) == 0:
        cand = use[base]['Recording'].unique()
    return cand


def build_zone_map(df, npz_dir, out_dir, drop_db=5.0, min_db=2.0, soft=True, min_cells=40,
                   min_component_fraction=0.3):
    use = df[df['Use']]

    # --- alapvonal: üres autó + tárgyas jelenetek (ezekben nincs élő mikromozgás)
    base_recs = use[use['Scene_Class'].isin(['Empty', 'Object'])]['Recording'].unique()
    if len(base_recs) == 0:
        raise RuntimeError('Nincs üres/tárgyas alapvonal felvétel.')
    print(f'[base] alapvonal {len(base_recs)} felvételből: {list(base_recs)}')
    base = [recording_evidence(df, r, npz_dir) for r in base_recs]
    base_resp = np.mean([b['resp_power'] for b in base], axis=0)
    base_ram = np.mean([b['static_ram'] for b in base], axis=0)

    # --- ülésenkénti bizonyíték: egyszemélyes, nyugodt, biztos címkéjű felvételek, mindkét kampányból
    evid, used = {}, {}
    for s in SEATS:
        cand = select_candidates(use, s)
        if len(cand) == 0:
            print(f'[!] {s}: NINCS egyszemélyes felvétel -> a zóna maszkja üres marad')
            continue
        e = [recording_evidence(df, r, npz_dir) for r in cand]
        evid[s] = np.mean([x['resp_power'] for x in e], axis=0) - base_resp
        used[s] = list(cand)
        print(f'[zone] {s}: {len(cand)} felvétel {list(cand)} | csúcs {evid[s].max():.1f} dB az alapvonal felett')

    # --- maszkok: a csúcs alatt drop_db-vel, és a nyertes zóna viszi a cellát
    # A nyers dB-ben való összehasonlítás torzít: az RR zóna 6 felvétel átlaga, ezért simább és
    # alacsonyabb csúcsú (47 dB), míg a D egyetlen felvételé (60 dB). A győztes-választásnál így a
    # jól mintavételezett zóna rendszeresen alulmaradna. Ezért zónánként a saját eloszlásához
    # képesti percentilis-rangra normalizálunk, és a rang dönt.
    Zshape = base_resp.shape
    stack = np.full((len(SEATS),) + Zshape, -np.inf, np.float32)
    rank = {}
    for i, s in enumerate(SEATS):
        if s not in evid:
            continue
        e = evid[s]
        r = np.empty(e.size, np.float32)
        r[np.argsort(e.ravel())] = np.arange(e.size, dtype=np.float32) / (e.size - 1)
        rank[s] = r.reshape(e.shape)
        keep = (e >= e.max() - drop_db) & (e >= min_db)
        stack[i] = np.where(keep, rank[s], -np.inf)
    # Ha egy zóna bizonyítéka nagyon csúcsos, a drop_db-s vágás pár cellát hagyna meg; a ROI pooling
    # ilyenkor zajos. Zónánként annyira lazítjuk a küszöböt, hogy legalább min_cells cella maradjon.
    for i, s_ in enumerate(SEATS):
        if s_ not in evid:
            continue
        e = evid[s_]
        n = int(np.isfinite(stack[i]).sum())
        if n < min_cells:
            thr = np.partition(e.ravel(), -min_cells)[-min_cells]
            thr = min(thr, e.max() - drop_db)
            stack[i] = np.where(e >= thr, rank[s_], -np.inf)
            print(f'   [{s_}] a maszk {n} celláról {int(np.isfinite(stack[i]).sum())} cellára bővítve '
                  f'(küszöb {e.max() - thr:.1f} dB a csúcs alatt)')

    owner = np.argmax(stack, axis=0)
    valid = np.isfinite(stack).any(axis=0)
    masks = np.zeros((len(SEATS),) + Zshape, np.float32)
    for i in range(len(SEATS)):
        sel_raw = valid & (owner == i) & np.isfinite(stack[i])
        sel = largest_component(sel_raw, min_fraction=min_component_fraction)
        dropped = int(sel_raw.sum() - sel.sum())
        if dropped:
            print(f'   [{SEATS[i]}] {dropped} cella eltavolitva (nem tartozott a legnagyobb '
                  f'osszefuggo folthoz -- kulon-allo masodlagos csucs)')
        if not sel.any():
            continue
        if soft:   # lágy súlyok: a zónán belüli bizonyíték erőssége (0..1)
            w = np.zeros(Zshape, np.float32)
            e = evid[SEATS[i]]
            span = max(e[sel].max() - e[sel].min(), 1e-3)
            w[sel] = np.clip((e[sel] - e[sel].min()) / span, 0.05, 1)
            masks[i] = w
        else:
            masks[i] = sel.astype(np.float32)
        print(f'   {SEATS[i]:3s}: {int((masks[i] > 0).sum()):5d} cella, súlyösszeg {masks[i].sum():.0f}')

    report = orientation_report(masks, evid)
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, 'zone_map.npz'), masks=masks, seats=np.array(SEATS),
                        base_resp=base_resp, base_ram=base_ram,
                        **{f'evidence_{s}': e for s, e in evid.items()})
    plot_zone_map(masks, evid, base_ram, out_dir, report)
    return masks, evid, report


def largest_component(mask3d, min_fraction=0.3):
    """
    Egy fizikai ülésnek alapvetően egy összefüggő foltot kellene adnia a bizonyíték-térképen.
    Kis mintaszámnál (3-6 felvétel egy zónára) viszont egy jól elkülönülő, de még mindig jelentős
    méretű másodlagos csúcs is lehet valódi jel (pl. egy másik alany kicsit máshogy ült, nem zajos
    kilógás), ezért nem csak a legnagyobb foltot tartjuk meg, hanem minden foltot, ami legalább a
    legnagyobb `min_fraction`-szerese. Így a nyilvánvalóan apró, zajos darabok kiesnek, egy komoly
    második csúcs viszont megmarad, nem vágja a maszkot indokolatlanul szűkebbre (ez korábban
    F1-visszaesést okozott: a maszk 18-55%-a veszett el zónánként, a kisebb maszk pedig zajosabb
    ZoneStats-statisztikát és szűkebb ROI/attention-priort adott).

    min_fraction=1.0 -> a régi, "csak a legnagyobb folt" viselkedés.
    min_fraction=0.0 -> semmi nem esik ki (csak a nyers küszöbölés számít).
    """
    if not mask3d.any():
        return mask3d
    if not _HAS_SCIPY:
        print('   [!] scipy nincs telepitve -- a tobb-foltos maszkok nem lesznek megtisztitva '
              '(pip install scipy ajanlott)')
        return mask3d
    structure = np.ones((3, 3, 3), dtype=bool)   # teljes (26-szomszédos) összekapcsoltság
    labeled, n = ndimage.label(mask3d, structure=structure)
    if n <= 1:
        return mask3d
    sizes = ndimage.sum(mask3d, labeled, range(1, n + 1))
    max_size = sizes.max()
    keep_labels = [i + 1 for i, sz in enumerate(sizes) if sz >= min_fraction * max_size]
    if len(keep_labels) < n:
        print(f'      ({n} folt talalva, {len(keep_labels)} maradt a >= {min_fraction:.0%} '
              f'meretkuszob felett; meretek: {sorted(sizes.astype(int), reverse=True)})')
    return np.isin(labeled, keep_labels)


def centroid(m, axis_kept):
    """A maszk súlypontja a megadott tengely mentén (0=R, 1=EL, 2=AZ)."""
    if m.sum() == 0:
        return np.nan
    w = m.sum(axis=tuple(a for a in range(3) if a != axis_kept))
    return float((w * np.arange(len(w))).sum() / w.sum())


def orientation_report(masks, evid):
    """Fizikai ellenőrzés: elöl/hátul a range, bal/jobb az azimut tengely mentén."""
    cr = {s: centroid(masks[i], 0) for i, s in enumerate(SEATS)}
    ca = {s: centroid(masks[i], 2) for i, s in enumerate(SEATS)}
    ce = {s: centroid(masks[i], 1) for i, s in enumerate(SEATS)}
    front = np.nanmean([cr[s] for s in FRONT_SEATS])
    rear = np.nanmean([cr[s] for s in REAR_SEATS])
    left = np.nanmean([ca[s] for s in LEFT_SEATS])
    right = np.nanmean([ca[s] for s in RIGHT_SEATS])
    print('\n[orientáció] zóna-súlypontok (bin):')
    for s in SEATS:
        print(f'   {s:3s}  range {cr[s]:5.1f} | eleváció {ce[s]:4.1f} | azimut {ca[s]:5.1f}')
    ok_range = not np.isnan(front + rear) and front < rear
    print(f'   elöl (D,FP) range {front:.1f} vs hátul (RL,RC,RR) {rear:.1f} -> '
          f"{'OK, az elülső ülések közelebb vannak' if ok_range else 'GYANÚS: az elülső ülések nem közelebbiek!'}")
    print(f'   bal (D,RL) azimut {left:.1f} vs jobb (FP,RR) {right:.1f} -> '
          f"a bal oldal a {'kisebb' if left < right else 'nagyobb'} azimut binek felé esik")
    print('   Ha ez ellentmond a radar felszerelésének, állítsd át a FLIP_AZ (vagy FLIP_EL) kapcsolót\n'
          '   a generate_pseudo_dataset_v2.py-ban, és futtasd újra a kinyerést + ezt a kalibrációt.')
    # átfedés-vizsgálat: mennyire válnak szét a zónák
    ov = np.zeros((len(SEATS), len(SEATS)))
    for i, a in enumerate(SEATS):
        for j, b in enumerate(SEATS):
            d = np.minimum(masks[i], masks[j]).sum()
            ov[i, j] = d / max(masks[i].sum(), 1e-6)
    print('[orientáció] maszk-átfedés (sor zóna hányad része esik az oszlop zónába):')
    print(pd.DataFrame(ov, index=SEATS, columns=SEATS).round(2).to_string())
    return {'range_centroid': cr, 'az_centroid': ca, 'el_centroid': ce, 'front_rear_ok': bool(ok_range),
            'left_smaller_az': bool(left < right)}


def plot_zone_map(masks, evid, base_ram, out_dir, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(SEATS)
    fig, ax = plt.subplots(3, n + 1, figsize=(3.2 * (n + 1), 9))
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    ax[0, 0].imshow(base_ram, aspect='auto', origin='lower', cmap='magma')
    ax[0, 0].set_title('alapvonal statikus RAM\n(range x azimut)', fontsize=9)
    ax[1, 0].axis('off')
    ax[2, 0].axis('off')
    for i, s in enumerate(SEATS):
        e = evid.get(s)
        m = masks[i]
        if e is None:
            ax[0, i + 1].set_title(f'{s}: nincs adat', fontsize=9)
            continue
        ax[0, i + 1].imshow(e.max(axis=1), aspect='auto', origin='lower', cmap='magma')
        ax[0, i + 1].contour(m.max(axis=1), levels=[0.01], colors='cyan', linewidths=1)
        ax[0, i + 1].set_title(f'{s}: bizonyíték (dB)\nrange x azimut', fontsize=9)
        ax[1, i + 1].imshow(e.max(axis=2), aspect='auto', origin='lower', cmap='magma')
        ax[1, i + 1].contour(m.max(axis=2), levels=[0.01], colors='cyan', linewidths=1)
        ax[1, i + 1].set_title('range x eleváció', fontsize=9)
        ax[2, i + 1].imshow(m.max(axis=1), aspect='auto', origin='lower', cmap='viridis', vmin=0, vmax=1)
        ax[2, i + 1].set_title('ROI maszk (range x azimut)', fontsize=9)
    fig.suptitle('Zónatérkép')
    plt.tight_layout()
    p = os.path.join(out_dir, 'zone_map.png')
    plt.savefig(p, dpi=110)
    plt.close()
    print(f'\n[+] ábra: {p}  <- EZT NÉZD MEG az orientáció megerősítéséhez')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz-dir', required=True)
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--drop-db', type=float, default=5.0)
    ap.add_argument('--min-db', type=float, default=2.0)
    ap.add_argument('--min-cells', type=int, default=40)
    ap.add_argument('--min-component-fraction', type=float, default=0.3,
                    help='0..1: a legnagyobb folt hany szazalekaig nagy mellekfoltokat tartsunk '
                         'meg (1.0 = csak a legnagyobb folt, a regi, szigoru viselkedes)')
    a = ap.parse_args()
    out_dir = a.out_dir or a.npz_dir
    df = load_window_labels(os.path.join(a.npz_dir, 'labels_windows.csv'), a.npz_dir)
    build_zone_map(df, a.npz_dir, out_dir, a.drop_db, a.min_db, min_cells=a.min_cells,
                   min_component_fraction=a.min_component_fraction)


if __name__ == '__main__':
    main()