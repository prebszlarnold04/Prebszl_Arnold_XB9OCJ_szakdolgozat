"""
Zala measurements címkék (az új CSV formátumra épülő label parser)

A címkék egyetlen forrása az extraktor által írt labels_windows.csv (Live_*, Seat_* oszlopok).
A mappanevet / Recording nevet arra használjuk, hogy ellenőrizzük, konzisztens-e a CSV-ből kiolvasott
Seat_* értékekkel (pl. ha a név szerint P-RR van, de a CSV Seat_RR='empty', arra hibát jelez).

Ülés sorrend (Z1..Z5): D, FP, RL, RC, RR

A két kampány szerepkódjait a parser egységesíti:
  - régi kampány (P, D, C): P -> human, D -> dummy, C -> child_seat
  - új kampány   (H, D, O): H -> human, D -> dummy, O -> object
A gyerekülés (child_seat) külön kód marad dummy/object mellett, mert CPD szempontból
ez a legfontosabb negatív kontroll; a Live_* ellenőrzésnél viszont dummy/object/child_seat
egyformán nem-élőnek (Live=0) számít.
"""
import os
import re
import numpy as np
import pandas as pd

SEATS = ['D', 'FP', 'RL', 'RC', 'RR']
EMPTY, HUMAN, DUMMY, OBJECT, CHILD_SEAT = 0, 1, 2, 3, 4
NONLIVING = (DUMMY, OBJECT, CHILD_SEAT)

# A CSV-ben lévő string és betűkódok átalakítása belső integer kódokká.
# 'P' a régi kampány "human" szerepkódja, 'H' az újé; 'D' (dummy) mindkét kampányban azonos.
# 'C'/'CHILD_SEAT' a régi kampány gyerekülése -> külön kód (nem OBJECT), mert CPD-szempontból
# ez a legfontosabb negatív kontroll, bár Live_* szempontjából object-tel egyenértékű.
STR_TO_CODE = {
    'EMPTY': EMPTY, 'E': EMPTY,
    'HUMAN': HUMAN, 'H': HUMAN, 'P': HUMAN,
    'DUMMY': DUMMY, 'D': DUMMY,
    'OBJECT': OBJECT, 'O': OBJECT,
    'CHILD_SEAT': CHILD_SEAT, 'C': CHILD_SEAT
}

LIVE_COLS = [f'Live_{s}' for s in SEATS]
SEAT_COLS = [f'Seat_{s}' for s in SEATS]

# Az elvárt új CSV fejléc (az extraktor kimenetének pontos oszlopsora)
REQUIRED_HEADER = (
    'Filename,Recording,Win_Idx,Start_Frame,Frames,T_Start_s,N_Bad_Frames,'
    'Seat_D,Seat_FP,Seat_RL,Seat_RC,Seat_RR,'
    'Live_D,Live_FP,Live_RL,Live_RC,Live_RR,'
    'N_Human,N_Object,Scene_Class,Dataset,Scenario_ID,Vehicle,Behaviour,'
    'Outside,Window,Engine,AC,Door,BPM,Scenario_Note,'
    'Label_Uncertain,Label_Issues,Label_Corrected,Timestamp,Session,Local_Time'
)
REQUIRED_COLUMNS = REQUIRED_HEADER.split(',')

# Régi formátum regex (c01_P-RR_E0_AC0_0)
FOLDER_RE = re.compile(
    r'^(?P<id>c\d+)_(?P<occ>.+?)_(?P<eng>E[01])_(?P<ac>AC[01])_(?P<door>\d+)(?:_(?P<scen>.+))?$',
    re.IGNORECASE
)

def parse_recording_name(name):
    """Recording / Mappa név -> ülés kódok (integer). Támogatja a régi és új (1-1-1_prius_...) formátumot is."""
    name = str(name).upper().strip()
    
    # 1. Régi formátum keresése
    fname = re.sub(r'(?<=_)EO(?=_)', 'E0', name, flags=re.IGNORECASE)
    fname = re.sub(r'(?<=_)ACO(?=_)', 'AC0', fname, flags=re.IGNORECASE)
    m = FOLDER_RE.match(fname)
    if m:
        meas_id = m.group('id')
        occ = m.group('occ').upper()
        seats = {s: EMPTY for s in SEATS}
        if occ != '0':
            roles, seat_part = occ.split('-', 1) if '-' in occ else ('P', occ)
            seat_list = [s for s in re.split(r'_AND_|_', seat_part) if s]
            role_seq = roles * len(seat_list) if len(roles) == 1 else roles
            for r, s in zip(role_seq, seat_list):
                if s in SEATS and r in STR_TO_CODE:
                    seats[s] = STR_TO_CODE[r]
        return seats, meas_id, occ

    # 2. Új formátum keresése (pl. 1-1-1_prius_E_E_O_E_E_static_out-none_close)
    if '_PRIUS_' in name:
        parts = name.split('_')
        try:
            prius_idx = parts.index('PRIUS')
            roles = parts[prius_idx + 1 : prius_idx + 6]
            if len(roles) == 5:
                seats = {s: EMPTY for s in SEATS}
                for i, s in enumerate(SEATS):
                    r = roles[i]
                    seats[s] = STR_TO_CODE.get(r, EMPTY)
                meas_id = parts[0]
                occ_str = '-'.join(roles)
                return seats, meas_id, occ_str
        except (ValueError, IndexError):
            pass
            
    return None, None, None


def load_window_labels(csv_path, npz_dir=None, max_bad_frames=4, drop_uncertain=True, verbose=True):
    """
    Beolvassa és ellenőrzi a labels_windows.csv-t. Visszaad: DataFrame 'Use' (bool) és 'Group' oszloppal.
    """
    df = pd.read_csv(csv_path)
    
    # Ellenőrizzük, hogy az új CSV tartalmazza-e az elvárt oszlopokat
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f'Hiányzó oszlopok a CSV-ben: {missing} (régi extraktor kimenete?)')

    # --- 1. CSV <-> Recording név konzisztencia és belső logikai ellenőrzés
    bad = []
    for rec, grp in df.groupby('Recording'):
        seats, meas_id, occ_str = parse_recording_name(rec)
        if seats is None:
            # Ha nem tudjuk értelmezni a nevet, de a CSV valid, nem dobunk azonnal hibát, csak megyünk tovább
            continue
            
        row = grp.iloc[0]
        for s in SEATS:
            # a) Seat oszlop check (CSV stringet integerre alakít)
            csv_seat_str = str(row[f'Seat_{s}']).upper()
            csv_seat_val = STR_TO_CODE.get(csv_seat_str, -1)
            if csv_seat_val == -1:
                try: csv_seat_val = int(float(row[f'Seat_{s}'])) # Ha mégis szám lenne
                except: pass
                
            if csv_seat_val != seats[s]:
                bad.append(f'{rec}: {s} Seat CSV="{row[f"Seat_{s}"]}" név szerint={seats[s]}')
                
            # b) Live oszlop check (Csak és kizárólag HUMAN (1) esetén legyen 1)
            expected_live = 1 if seats[s] == HUMAN else 0
            if int(row[f'Live_{s}']) != expected_live:
                bad.append(f'{rec}: {s} Live CSV={row[f"Live_{s}"]} név szerint={expected_live}')
                
        # c) N_Human és N_Object összegzés ellenőrzése
        expected_n_human = sum(1 for s in SEATS if seats[s] == HUMAN)
        if int(row['N_Human']) != expected_n_human:
            bad.append(f'{rec}: N_Human CSV={row["N_Human"]} számolt={expected_n_human}')
            
        expected_n_obj = sum(1 for s in SEATS if seats[s] in NONLIVING)
        if int(row['N_Object']) != expected_n_obj:
            bad.append(f'{rec}: N_Object CSV={row["N_Object"]} számolt={expected_n_obj}')

    if bad:
        print('Címke-ellentmondás figyelmeztetés:\n  ' + '\n  '.join(bad[:10]) + f'\n  ... (összesen {len(bad)} db eltérés)')

    # --- 2. Használhatóság (Use & Group)
    df['Meas_ID'] = df['Recording'].apply(lambda x: parse_recording_name(x)[1] or 'UNKNOWN')
    df['Occupancy_Str'] = df['Recording'].apply(lambda x: parse_recording_name(x)[2] or 'UNKNOWN')
    df['Group'] = df['Meas_ID'].astype(str) + '_' + df['Occupancy_Str'].astype(str)
    
    reasons = pd.Series('', index=df.index)
    reasons[df['N_Bad_Frames'] > max_bad_frames] += 'bad_frames;'
    if drop_uncertain:
        reasons[df['Label_Uncertain'] == 1] += 'uncertain;'
        
    if npz_dir is not None:
        exists = df['Filename'].map(lambda f: os.path.exists(os.path.join(npz_dir, f)))
        reasons[~exists] += 'missing_npz;'
        
    df['Exclude_Reason'] = reasons
    df['Use'] = reasons == ''

    if verbose:
        u = df[df['Use']]
        print(f"[labels] {len(df)} ablak / {df['Recording'].nunique()} felvétel; használt: {len(u)} ablak")
        ex = df[~df['Use']].groupby('Recording')['Exclude_Reason'].agg(lambda r: f'{len(r)} ablak ({r.iloc[0]})')
        for rec, why in ex.items():
            print(f"         kizárva: {rec}: {why}")
        print('[labels] élő pozitív ablak / felvétel zónánként:',
              {s: f"{int(u[f'Live_{s}'].sum())}/{u[u[f'Live_{s}'] == 1]['Recording'].nunique()}" for s in SEATS})
        print('[labels] tárgy (dummy/object/child_seat) ablak zónánként:',
              {s: int(u[f'Seat_{s}'].astype(str).str.lower().isin(['dummy', 'object', 'child_seat']).sum()) for s in SEATS})
              
    return df


def zone_targets(df):
    """(N, 5) float32 – élő utas zónánként."""
    return df[LIVE_COLS].to_numpy(np.float32)

def zone_objects(df):
    """(N, 5) bool – nem élő tárgy (dummy / object / child_seat) a zónában."""
    # A gyerekülés (child_seat) is idetartozik: Live szempontjából ugyanúgy nem élő,
    # és CPD-szempontból ez a legfontosabb negatív kontroll zóna.
    return df[SEAT_COLS].map(lambda x: str(x).lower() in ['dummy', 'object', 'child_seat', 'd', 'o', 'c']).to_numpy()