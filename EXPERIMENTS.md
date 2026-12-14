# Kísérleti protokoll a szakdolgozathoz (A–F ágak, ablációk, robusztusság)

Ez a csomag a meglévő pipeline-t egészíti ki úgy, hogy a dolgozat összes kísérleti ága
ugyanazon a protokollon fusson: azonos 5-fold StratifiedGroupKFold, azonos seedek (42–46),
azonos metrikák és kimeneti formátum. A meglévő fájlok (train_cpd.py, cpd_model_zone.py,
datahandler.py, label_parser_zala.py, calibrate_zones.py) **nem változtak**; minden új funkció
új fájlban van, és kapcsolóval érhető el. Az alapértelmezés továbbra is a D ág
(cross_attn, β = 6,0, önfigyelem, kemény negatív 3/2).

## 1. Fájlok

| Fájl | Szerep |
|---|---|
| `exp_arms.py` | az ágak egyetlen nyilvántartása, a D-től való eltérésként megadva |
| `exp_train.py` | egy (ág, seed) futás: konfiguráció feloldása, tanítás, OOF, summary.json, erőforrásmérés |
| `exp_data.py` | protokoll-foldok, R1 (foldonkénti zónatérkép), R2 (szcenárió-csoportok), rövid ablak kiértékeléskor, pontfelhő-adathalmaz |
| `exp_metrics.py` | önálló metrikák az OOF CSV-kből (a train_cpd definícióival azonosak) + jelenetszintű metrikák |
| `cpd_model_zone_exp.py` | a ZoneROICPD ablációs változata (E3, E5, I1–I4) |
| `cpd_model_pointcloud.py` | F1/F2: PointNet-lite, zónánkénti pooling |
| `extract_pointcloud.py` | CA-CFAR a meglévő resp_power térképeken, K = 64 pont, információvesztés-mérés |
| `plot_pointcloud_check.py` | ellenőrző ábra (16 cm, 300 dpi) |
| `hybrid_oof.py` | H0: a D és egy olcsó ág késői fúziója és kaszkádja a kész OOF-okból, tanítás nélkül |
| `cpd_model_hybrid.py` | H1: a D és az F zónatokenjeinek fúziója az önfigyelés előtt (kiegészítő ág) |
| `run_experiments.py` | ágak × seedek futtatója, folytatható |
| `aggregate_results.py` | results_long.csv, ágankénti átlag ± szórás (CSV + Markdown), zavar- és lokalizációs mátrixok |
| `check_runs.py` | a meglévő runs/cv_run/42–46 konfigurációjának ellenőrzése, a megfelelők átvétele |
| `tests/` | egységtesztek, szintetikus adathalmaz, végponttól végpontig füstpróba |

## 2. Az egységes protokoll

* **A seed vezérel mindent.** A fold-felosztás véletlenmagja maga a seed (`--fold-seed-mode seed`,
  alapértelmezés), a belső validációs leválasztásé `seed + k`, az inicializálásé és az augmentációé
  foldonként `seed + 1000·k`. Azonos seed → azonos fold minden ágon (teszt:
  `tests/test_protocol.py::test_same_seed_same_folds_on_every_arm`). A foldonkénti újravetés miatt
  egy megszakított és folytatott futás bitre ugyanazt adja, mint a megszakítás nélküli (ellenőrizve).
* **Eltérés a korábbi train_cpd.py-tól:** ott a `fold_seed` fixen 42 volt, és csak a modell seedje
  változott. A régi viselkedés `--fold-seed-mode fixed` kapcsolóval elérhető. Emiatt a meglévő
  D futások közül valószínűleg csak a 42-es felel meg az új protokollnak (lásd 6. pont, `check_runs.py`).
* **Metrikák**: a train_cpd.zone_report összes mérőszáma, kiegészítve jelenetszintű AUROC-val,
  érzékenységgel, specificitással, F1-gyel és téves riasztási aránnyal tárgyas/bábus és üres
  jeleneteken (ez az A ág közös nyelve a többivel). Jelenetpontszám = a zónavalószínűségek maximuma.
* **Kimenet minden ágon azonos sémájú**: `oof_predictions.csv` (Filename, Recording, Group, Fold,
  Dataset, Scene_Class, Live_*, Seat_*, p_D … p_RR, p_scene). Az A ágnál a zónaoszlopok üresek.
* **summary.json**: `status`, `arm`, `seed`, `fold_seed`, `folds_hash`, `cfg_hash`, `n_params`,
  `input_keys`, a teljes **feloldott** `cfg` (modelltípus, model_kwargs, bemenetek, kemény negatív
  szorzók, augmentáció, crop, R1/R2, zone_map útja és md5-je, pontfelhő md5), `scene` metrikák,
  `zone_table`, `resources`, foldonkénti adatok (epochok, legjobb val loss, R1 tartalékzónák), verziók.

### Metrikák definíciói (exp_metrics.py, aggregate_results.py)

**Közös szabályok.**
* *Egység:* egy ablak (80 frame, 8 s) egy zónára vonatkozó döntése (ablak × zóna). A „jelenet" a jelenetszintű
  metrikáknál is egy ablak; a felvételszintű `Scene_Class` (Living / Object / Empty) csak címke.
* *Küszöb:* fix 0,5 (`tune_threshold = False`), a teszt-fold nem vesz részt a küszöb- vagy modellválasztásban;
  a korai leállás a belső validációs csoportokon fut. Az AUROC és a lokalizáció küszöbfüggetlen.
* *Poolozás:* a metrikák a seedenként összegyűjtött (poolozott) out-of-fold predikciókból készülnek, nem a
  foldonkénti értékek átlagából. A kettő eltérhet (pl. az AUROC-nál a poolozott érték a fold-modellek
  kalibrációs különbségeit is bünteti).
* *Mikró / makró:* a mikró a zónák TP/FP/FN/TN összegéből számol; a makró a zónánkénti értékek egyszerű átlaga
  (a zónák egyenlő súlyúak, a NaN-t kihagyja). A D és FP zóna kevés felvételből áll (6–6 egyszemélyes felvétel).
* *Nem definiált érték:* a recall, a specificitás és az AUROC NaN, ha nincs pozitív vagy negatív eset.
  A precision és az F1 jelenleg 0,0 (és nem NaN), ha TP + FP = 0, illetve TP = 0; az OOF-táblákban ilyen eset
  nem fordul elő, a foldonkénti sorokban igen (a D/FP zónában 95 zóna × fold sorban nincs pozitív ablak).
* *± érték:* a seedek közötti szórás (ddof = 1, n = 5). A seed a fold-felosztást és az inicializálást változtatja;
  ugyanaz az ablak- és felvételhalmaz (1631 ablak, 99 csoport) van minden seed alatt, ezért ez nem adat-mintavételi
  bizonytalanság. A független egység a felvétel/csoport; az „Empty" osztály csak 4 felvétel (75 ablak), az „Object" 27
  (441 ablak), a „Living" 75 (1115 ablak).

**Zónaszintű mérőszámok** (zónák: D, FP, RL, RC, RR):

| Mérőszám | Definíció | Megjegyzés |
|---|---|---|
| Accuracy | (TP + TN) / N, mikró: a poolozott cellákon | a triviális „minden zóna üres" prediktor 0,833; ehhez kell viszonyítani |
| Precision | TP / (TP + FP) | |
| Recall | TP / (TP + FN); Makro-recall: a zónák átlaga | |
| Mikro-F1 | a poolozott TP/FP/FN-ből, a pozitív osztályra | |
| Specificitás (zóna, mikró) | TN / (TN + FP) a poolozott cellákon | **nem azonos** a jelenetszintű specificitással |
| Lokalizáció (kiegyens.) | csak az egyszemélyes ablakokon (868 az 1631-ből): a valós zóna vs. a legnagyobb valószínűségű zóna, a zónánkénti recall átlaga | véletlen szint 0,20, többségi baseline 0,357; a kétszemélyes és üres ablakokat nem értékeli |
| AUROC (zóna) | zónánként a poolozott OOF-on; a makró a zónák átlaga | |
| Legrosszabb zóna tárgy-FP (zónaszint) | zónánként azon ablakok pozitív predikciós aránya, ahol az adott zónában `dummy` / `object` / `child_seat` ül; az érték a zónák maximuma | a nevezőben olyan ablakok is vannak, ahol egy *másik* zónában élő ember ül, ezért szomszédzóna-keveredést is mér; **nem jelenetszintű téves riasztás**, és a maximum felfelé torzít |

**Jelenetszintű mérőszámok** (minden ág, az A-val összevethető): jelenetpontszám = a zónavalószínűségek maximuma
(az A ágnál a logisztikus regresszió kimenete); pozitív döntés, ha ≥ 0,5. Pozitív eset: bárhol élő utas (`y_any`); negatív:
tárgy vagy üres jelenet.

| Mérőszám | Definíció |
|---|---|
| Jelenet-AUROC | AUROC(`y_any`, jelenetpontszám) |
| Érzékenység / Specificitás (jelenet) / Precision / F1 | a fenti pozitív/negatív felosztáson |
| Jelenet tárgy-FP (jelenetszint) | a `Scene_Class = Object` ablakok azon aránya, ahol a jelenetpontszám ≥ küszöb |
| Jelenet téves riasztás (üres) | ugyanez az `Empty` ablakokra (felbontása 1/75) |

A jelenetszintű F1 és érzékenység prevalenciafüggő (1115 : 516 az élő : nem élő arány), ezért a Mikro-F1-gyel
nem összemérhető.

**Erőforrások.** *Paraméter:* a `requires_grad` paraméterek összege (az A ágnál 7 = 6 együttható + torzítás; a
StandardScaler és a jellemzőszámítás költsége nincs benne). *FLOPs:* `FlopCounterMode` + az LSTM analitikus
költsége, 1 MAC = 2 FLOP, csak mátrixműveletek, véletlen bemeneten. *CPU-idő:* eval mód, 1 szál, batch = 1,
3 bemelegítő futás, 20 mérés mediánja, ágankénti egyetlen mérés (minden seedre azonos); az értékek terhelésfüggők,
a kis különbségek zajnak tekintendők. *CFAR-idő:* 12 valós ablak × 3 ismétlés (36 mérés) mediánja.

**Aggregált kimenetek** (`aggregate_results.py`): `results_by_arm.md` (fő tábla), `results_scene_level.md`
(jelenetszintű), `results_supplementary.md` (makró accuracy/precision/F1, zóna-AUROC, triviális baseline,
ablakszámok), `results_by_zone.md/.csv` (zónánkénti tábla ágankként).

## 3. Az ágak

| Ág | Változtatás a D-hez képest | Kapcsolók (exp_train) | KK |
|---|---|---|---|
| A | jelenetszintű logisztikus regresszió 6 kézi jellemzőn | `--arm A` | KK2 |
| B | CoreDualBranchCPD, bemenet **spatial + liveness** | `--arm B` | KK4 |
| C | kemény ROI-pooling, önfigyelem nélkül, kemény negatív nélkül (kumulatív) | `--roi-mode pool --no-self-attention --no-hard-neg` | KK4 |
| Ciso | csak a kemény ROI-pooling (önfigyelem és kemény negatív bekapcsolva) | `--roi-mode pool` | KK4 |
| D | változatlan | | KK1–4 |
| E1 | önfigyelem nélkül | `--no-self-attention` | KK4 |
| E2 | kemény negatív szorzók = 1 (a zónánkénti kiegyensúlyozás marad) | `--no-hard-neg` | KK4 |
| E3 | BiLSTM helyett transzformátor-kódoló, szinuszos pozíciókódolással | `--temporal transformer` | KK3 |
| E4_β | β ∈ {0; 1,5; 3; 6; 12} (E4_6 = D, nem fut újra) | `--cross-attn-bias β` | KK4 |
| E5 | időbeliség nélkül (időátlag) | `--temporal mean` | KK3 |
| E6_T′ | T′ ∈ {20; 40; 60} frame tanításkor és kiértékeléskor | `--crop-frames T′` | KK3 |
| I1–I4 | spatial / +resp_power / +resp_ratio / csak ZoneStats | `--inputs spatial,resp_power` | KK2 |
| F1, F2 | pontfelhő, PointNet-lite (F2: + önfigyelem) | `--arm F1` | KK1, KK2 |

A C három kapcsolója külön-külön is használható (exp_train.py és train_cpd.py is).

### Megvalósítási döntések, amelyeket a dolgozatban érdemes rögzíteni

* **E3.** A cpd_model_zone eredeti `use_transformer=True` ága pozíciókódolás nélküli, ami a
  frame-sorrendre érzéketlen halmazmodell (teszt igazolja). Az E3 ezért szinuszos pozíciókódolást
  kap (paramétermentes, bármely T′-re működik). Az eredeti változat kiegészítő ágként `E3np` néven
  futtatható.
* **E5 pontos változata.** A kereszt-figyelem (ROI) kimenetét a meglévő vetítés (Linear 2C → 96,
  LayerNorm, SiLU) frame-enként 96 dimenzióra képezi; ezeket a zónánkénti frame-vektorokat a T
  tengely mentén egyszerűen átlagoljuk. Ez pontosan a BiLSTM + időátlag helyére lép, a token
  mérete (96 + 48 = 144) és a modell többi része változatlan; a paraméterszám pontosan a BiLSTM
  56 064 paraméterével csökken.
* **E6 korlátja.** A rövid ablak a spatial térkép időtengelyét vágja (tanításkor véletlen,
  kiértékeléskor középső T′ frame), újrakinyerés nélkül. Két dolog azonban a 80 frame-es ablakból
  marad: (1) a resp_power és resp_ratio ablakszintű térkép (időtengelye nincs), (2) a spatial
  térkép statikus háttérkivonása a 80 frame-es átlaggal történt. Az E6 tehát a **tér-időbeli ág
  megfigyelési hosszát** méri, nem egy teljesen rövid megfigyelést. A légzéstérkép hatása nélküli
  változat kiegészítő ágként fut: `E6x_20/40/60` (csak spatial). A valóban rövid megfigyeléshez az
  extraktort kellene rövidebb ablakkal újrafuttatni.
* **I1–I4.** Az elhagyott bemenetekhez nem készül normalizálási statisztika és nem töltődik be
  adat; a token mérete igazodik (I1: 96, I2/I3: 144, I4: 48), a fejek és az önfigyelem ehhez
  méreteződnek.
* **ZoneROICPDExp = ZoneROICPD.** Alapkapcsolókkal a kísérleti modell modulnevei, paraméterei,
  inicializálása és kimenete azonos az eredetivel (teszt), így az ablációk tényleg egyetlen
  változtatást jelentenek.

### F ág: pontfelhő a meglévő térképekből

* **Bemenet: resp_power, nem a spatial időátlaga.** Indoklás: (1) a pontonként előírt eleváció
  csak így adódik közvetlenül, mert a spatial már elevációra összegzett; (2) a resp_power a
  légzéssávba eső dinamikus teljesítmény, a statikus clutter már kiesett, tehát ez felel meg a
  klasszikus utastéri láncnak (statikus clutter eltávolítás, majd CFAR); (3) a resp_ratio
  ugyanazon a rácson van, a pont 5. jellemzője cellapontosan kiolvasható.
* **CA-CFAR, előre rögzített paraméterekkel** (semmilyen hangolás, így szivárgásmentes és
  foldfüggetlen): elevációnként a range–azimut síkon, védőcellák 1 × 1, tanulócellák 3 × 2
  (N = 54), Pfa = 10⁻³ → α = 7,37 (8,7 dB). Összevetésül a mérési konfiguráció a radar saját
  CFAR-jára 9,0 dB-t ír elő. A K = 64 legerősebb pont marad, kitöltéssel és maszkkal.
* **Pontjellemzők**: távolság (m, 0,0916 m/bin), azimut és eleváció (fok, λ/2 elemtávolságot
  feltételezve), teljesítmény (dB), resp_ratio. Standardizálás a tanító fold pontjaiból.
* **Zónához rendelés**: a legnagyobb maszksúlyú zóna (kemény hozzárendelés), az adatbetöltőben,
  így a range-eltolás után is helyes; R1 mellett a fold saját zónatérképével.
* **Modell**: megosztott MLP (5 → 64 → 128), zónánként átlag + maximum + log(1 + pontszám),
  vetítés a D tokenméretére (144), üres zónánál tanulható „nincs pont” beágyazás, a D-vel azonos
  közös fej, zónaazonosító beágyazás nélkül. F2 = F1 + ugyanaz a ZoneSelfAttention, mint a D-ben.
* **Augmentáció**: pontelhagyás (10%), jitter, ±1 bin range-eltolás, és a D-vel azonos ±2,5 dB
  globális erősítés-eltolás. Azimut-tükrözés nincs.
* **Naplózás**: átlagos pontszám ablakonként, bemeneti méret (térkép: 147 456 B; pontfelhő:
  1 280 B), paraméterszám, FLOPs, CPU inferenciaidő.
* **Információvesztés (4.7)**: `pointcloud_info_loss.csv` minden F futásban (a fold saját
  maszkjával) és az aggregátumban ágankénti átlaggal; a kinyeréskor a teljes zónatérképpel is
  (`pointcloud_k64_info_loss.csv`, a K-vágás előtti összes detekcióra is).

### Robusztussági kapcsolók (alapból KI)

* **R1 `--r1`**: foldonként a calibrate_zones.py a fold tanító felvételeiből (a teszt fold
  kizárásával) építi a zónatérképet; a modell és a pontfelhő-ág is azt használja. Ha egy zónához a
  fold tanítóhalmazában nincs egyszemélyes felvétel (R2 mellett gyakori, mert egy ülés összes
  egyszemélyes felvétele egy csoport), a zóna a fold többszemélyes tanító felvételeiből
  kalibrálódik; ezt a napló és a summary.json jelzi (`zone_map_fallback_zones`).
* **R2 `--r2`**: a 2026_09 kampányban a csoport = üléskódok (a korrigált címkékből) + viselkedés
  + külső mozgás + ablakállapot; a szcenárió-azonosító és a légzésszám nem része. A 2026_07
  kampányban a felvétel marad.
* R1/R2 futások külön könyvtárba kerülnek (`D_R1`, `D_R2`, `D_R1_R2`).

## 4. Erőforrások (mérve, a teljes mérésű rácson: R = 24, EL = 8, AZ = 16)

| Ág | Paraméter | FLOPs / ablak | Bemenet (B) |
|---|---|---|---|
| B | 281 413 | 0,638 G | 130 560 |
| C | 106 897 | 0,493 G | 147 456 |
| Ciso | 274 369 | 0,494 G | 147 456 |
| D | 283 009 | 0,625 G | 147 456 |
| E1 | 115 537 | 0,623 G | 147 456 |
| E3 | 301 729 | 0,652 G | 147 456 |
| E5 | 226 945 | 0,581 G | 147 456 |
| E6_20 / 40 / 60 | 283 009 | 0,158 / 0,314 / 0,469 G | 55 296 / 86 016 / 116 736 |
| I1 | 185 185 | 0,624 G | 122 880 |
| I2, I3 | 282 817 | 0,625 G | 135 168 |
| I4 | 24 481 | 0,30 M | 24 576 |
| F1 | 60 881 | 1,68 M | 1 280 |
| F2 | 228 353 | 3,35 M | 1 280 |

A FLOPs-számlálás két csapdáját kezeli az `exp_train.count_flops`: eval módban a PyTorch
figyelmi rétegei fuzionált kernelt hívnak, amit a FlopCounterMode nem lát, a CPU-s LSTM-et pedig
egyáltalán nem számolja. Ezért a számlálás train módban fut, az LSTM analitikusan adódik hozzá
(D: 44,2 MFLOP). **A dolgozat 0,58 GFLOP értéke ezek nélkül készült; a helyes érték 0,625 GFLOP.**
Az inferenciaidőt a futtató a saját gépeden méri (CPU, 1 szál, batch = 1, 20 mérés mediánja).
Az F ágaknál a `resources.json` és az összesítő tábla külön `CFAR (CPU, ms)` értéket is ad: a pontkinyerés
(CA-CFAR minden elevációra, K = 64 pont) ideje ablakonként, 12 egyenletesen választott valódi ablakon,
fájlbeolvasás nélkül; az `total_ms_median` a hálózat és a CFAR összege. A sűrű térképek előállítása
(nyalábformálás, légzéssáv-számítás) a sűrű és a ritka ágnál közös, ezért egyik időben sincs benne;
ezt a dolgozatban is ki kell mondani. A smoke-futás resources.json fájlját a teljes futás nem használja
újra (külön gyökér), az F ágak mérése tehát a teljes futásnál készül.

## 5. Parancsok

```
# 0) tesztek (szintetikus adaton, kb. 1 perc)
python -m pytest tests -q

# 1) a meglévő D futások ellenőrzése, a protokollnak megfelelők átvétele
python check_runs.py --runs runs/cv_run --npz-dir "<NPZ>"
python check_runs.py --runs runs/cv_run --npz-dir "<NPZ>" --adopt runs/exp

# 2) pontfelhő-kinyerés és ellenőrző ábra (a futtató hiány esetén maga is elvégzi)
python extract_pointcloud.py --npz-dir "<NPZ>"
python plot_pointcloud_check.py --npz-dir "<NPZ>" --out pointcloud_check.png

# 3) füstpróba a valódi adaton: minden ág, 1 fold, 1 epoch (kimenet: runs/smoke)
python run_experiments.py --npz-dir "<NPZ>" --smoke

# 4) a teljes kísérlet (21 tanított ág × 5 seed + A), folytatható
python run_experiments.py --npz-dir "<NPZ>"
#    vagy prioritás szerint, részletekben:
python run_experiments.py --npz-dir "<NPZ>" --arms D,C,Ciso,E1,E2
python run_experiments.py --npz-dir "<NPZ>" --arms I,E3,E5,E6
python run_experiments.py --npz-dir "<NPZ>" --arms E4,B,F,A

# 5) robusztusság (külön könyvtárba)
python run_experiments.py --npz-dir "<NPZ>" --arms D --r1
python run_experiments.py --npz-dir "<NPZ>" --arms D --r2
python run_experiments.py --npz-dir "<NPZ>" --arms D,F1 --r1 --r2

# 6) összesítés
python aggregate_results.py --root runs/exp
```

Egyedi kombináció: `python exp_train.py --arm D --seed 42 --npz-dir "<NPZ>" --roi-mode pool --no-hard-neg`.
A `--list` kapcsoló kiírja az összes ágat, a `--dry-run` a feloldott konfigurációkat.

## 6. A meglévő D futások (runs/cv_run/42–46)

A `check_runs.py` minden seed summary.json-ját összeveti a D elvárt konfigurációjával
(cross_attn_bias, roi_mode, önfigyelem, kemény negatív szorzók, zone_balance, augmentáció,
epochok, tanulási ráta, batch, küszöb, bemenetek), és külön jelzi, ha a `fold_seed` nem egyezik
a seeddel, ha a zónatérkép már nem létezik, vagy eltér a mostanitól (md5). A fix fold_seed=42-vel
készült futások közül csak a 42-es felel meg az új protokollnak; a többit újra kell futtatni
(a futtató ezt magától megteszi). A megfelelő futást az `--adopt` átveszi, így az nem fut újra.

## 7. Becsült futási idő

Mérési alap: a tesztkörnyezet 2 CPU-szálán egy D tanítólépés (batch 16) 0,92 s, egy kiértékelő
lépés 0,29 s. Valódi adaton foldonként kb. 1 060 tanító és 265 validációs ablak van, vagyis egy
epoch kb. 70 s 2 szálon. Átlagosan 15–20 epochot feltételezve (legfeljebb 30, türelem 6):

| | egy D futás (5 fold) | teljes kísérlet (≈ 77 D-egyenértékű futás) | füstpróba (22 futás) |
|---|---|---|---|
| GPU (egy közép- vagy felsőkategóriás kártya, 4 adatbetöltő) | 5–10 perc | 7–13 óra | 10–15 perc |
| CPU, 8 mag | 30–40 perc | 40–50 óra | 30–45 perc |
| CPU, 2 mag | 85–115 perc | 110–150 óra | 1,5–2 óra |

A D-egyenértékű terhelés ágankénti becslése: B 0,6; C és Ciso 0,8; E6 0,2 / 0,45 / 0,7;
I4 és F elhanyagolható; a többi kb. 1. A futtató minden futás után kiírja az eltelt és a hátralévő
időt; a füstpróba `history_fold0.csv` fájljának `sec` oszlopából a saját gépre pontos becslés adódik.

## 8. A változtatások összefoglalója

| Fájl | Függvény / osztály | Mi | Miért |
|---|---|---|---|
| exp_arms.py | `ARMS`, `EXTRA_ARMS`, `ALIASES`, `get_arm`, `expand_arms` | az összes ág a D-től való eltérésként | egy helyen látszik, mi változik; E4_6 = D nem fut kétszer |
| exp_train.py | `resolve_cfg`, `cfg_hash` | a teljes feloldott konfiguráció, hash | a summary.json-ból utólag ellenőrizhető, mi futott; eltérő régi futás nem keveredik |
| exp_train.py | `run_cv_exp`, `compute_weights` | a train_cpd tanítási ciklusa változatlan súlyozással, foldonkénti seeddel, foldszintű folytatással | azonos protokoll minden ágon, megszakítás után bitre azonos folytatás |
| exp_train.py | `run_baseline_exp` | A ág seedenként, ugyanazokon a foldokon, a közös OOF-sémában | A ág összevethetősége |
| exp_train.py | `measure_resources`, `count_flops` | paraméter, FLOPs (LSTM és figyelem helyesen), CPU-idő, bemeneti méret | KK1, 9. táblázat |
| exp_train.py | `oof_frame` | Fold, Group, Seat_*, p_scene oszlopok | egységes séma, foldonkénti metrikák utólag |
| exp_data.py | `protocol_folds`, `folds_hash` | a seed vezérli a foldot | 7. pont elvárása |
| exp_data.py | `WindowDatasetExp` | a crop kiértékeléskor is | E6 |
| exp_data.py | `build_fold_zone_map` | R1, tartalékkal | szivárgásmentes zónakalibráció |
| exp_data.py | `scenario_groups` | R2 | közel azonos felvételek ne kerüljenek két oldalra |
| exp_data.py | `PointCloudDataset`, `pointcloud_feat_stats` | F ág adatbetöltése, augmentáció, zónahozzárendelés | F1, F2 |
| exp_metrics.py | `all_metrics`, `scene_metrics`, `localization_matrix` | önálló metrikák CSV-ből | az összesítés torch nélkül, bárhol |
| cpd_model_zone_exp.py | `ZoneROICPDExp` | temporal = lstm / transformer (+PE) / mean, bemeneti részhalmazok | E3, E5, I1–I4 |
| cpd_model_pointcloud.py | `PointNetZoneCPD` | PointNet-lite, zónánkénti pooling, „nincs pont” beágyazás | F1, F2 |
| extract_pointcloud.py | `ca_cfar_2d`, `extract_window`, `zone_of_points`, `info_loss`, `extract_all` | CA-CFAR a resp_power térképen, K = 64 | F ág bemenete, 4.7 |
| plot_pointcloud_check.py | | ellenőrző ábra | 4.8 |
| run_experiments.py | | ágak × seedek, erőforrás ágonként, manifest, hibanapló, ETA | 6. pont |
| aggregate_results.py | | long tábla, seed-szintű tábla, átlag ± szórás CSV + Markdown, zavar- és lokalizációs mátrix | 6. pont |
| check_runs.py | | a D futások ellenőrzése és átvétele | D ág pontja |
| tests/ | | 72 teszt: forward és alak minden ágra, paraméter-különbségek, fold-determinizmus, crop, R1/R2, metrika-egyezés, CFAR, végponttól végpontig füstpróba | 7. pont |

## 10. Sűrű-ritka hibrid: H0 és H1 (kiegészítő vizsgálat)

**H0, késői fúzió tanítás nélkül (`hybrid_oof.py`).** A kész OOF-predikciókból dolgozik, ezért
csak a D és az olcsó ág (F2, F1 vagy I4) teljes futása kell hozzá. Azonos seednél a két ág
ugyanazon a felosztáson és belső validáción futott; a szkript ezt ellenőrzi (Filename és Fold).
Módszerek: átlag-fúzió; kaszkád, ahol az olcsó ág jelenetpontszáma kapuz, és a D csak az
átengedett ablakokon fut; a kapuküszöb foldonként az olcsó ág BELSŐ VALIDÁCIÓS predikcióiból
(a validációs élő ablakok r hányada jusson át, r = 1; 0,99; 0,95; 0,90), tesztcímke nélkül.
Kimenet a `<root>/_hybrid/` alatt: összesítő tábla (átlag ± szórás, várható FLOPs és CPU-idő),
komplementaritás (közös hibák, hibakorreláció, orákulum felső korlát), kaszkád-görbe,
ábra (16 cm, 300 dpi) és az előre rögzített H1-döntés (`h0_decision.md`).

```
python hybrid_oof.py --root runs/exp --cheap F2,I4,F1
```

**Előre rögzített döntési szabály a H1-re:** az átlag-fúzió párosított javulása a D-hez képest a
mikro-F1-ben vagy a kiegyensúlyozott lokalizációban átlagban nagyobb, mint a D seedek közötti
szórása, és a seedek legalább 80%-ában pozitív.

**H1, modellen belüli fúzió (`cpd_model_hybrid.py`, ág: `H1`).** A D zónatoken-útvonala
(önfigyelés és fej nélkül) és az F zónatoken-útvonala zónánként összefűzve, vetítve (288 -> 144),
majd a D-vel azonos ZoneSelfAttention és közös fej. Az építőelemek változatlanok (a teszt
ellenőrzi, hogy az ágak tokenjei egyeznek a szülőmodellekével). Adatbetöltő:
`exp_data.HybridDataset`; augmentációnál a pontfelhő ugyanazt a range-eltolást és erősítést
kapja, mint a sűrű térkép ugyanabban a mintában (teszt: `tests/test_hybrid.py`). A H1 a D teljes
költségét hordozza, számítást nem takarít meg; csak a pontosságra vonatkozó kérdést vizsgálja.
Kiegészítő ág: az `--arms all` nem futtatja, csak kifejezett kérésre:

```
python run_experiments.py --npz-dir "<NPZ>" --arms H1
```

A H1 hozzáadása a meglévő ágak konfigurációs hash-ét nem változtatja meg (ellenőrizve), így a
már kész futások folytatása és kihagyása változatlanul működik.

**Eredmények (2026-10-19):** H1, H1_R1, H1_R2, H1_R1_R2 (seed 42–46) és a D+D kontroll elkészült;
az elemzés a `hibrid_atfogo_elemzes.md`-ben, a táblák a `runs/exp/_hybrid/` alatt, az elemző
szkriptek a `runs/exp/_hybrid/_scripts/` alatt (`dd_control.py`, `h1_compare.py`, `h1_breakdown.py`).

## 9. A dolgozat szövegét érintő következmények

1. **3.7 Ismételhetőség**: a jelenlegi mondat („A foldok felosztását és a modell tanítását külön
   véletlenmag vezérli”) az új protokollal már nem igaz. Javaslat: „A foldok felosztását, a belső
   validációs leválasztást, az inicializálást és az augmentációt ugyanaz a véletlenmag (seed)
   vezérli, így azonos seed mellett minden kísérleti ág ugyanazt a felosztást kapja. Az eredményeket
   öt seeddel (42–46) megismételve, átlag ± szórás formában közöljük; a szórás így a tanítás és a
   felosztás véletlenségét együtt tartalmazza.”
2. **3.6, a 7. táblázat utáni bekezdés**: 0,58 GFLOP helyett 0,625 GFLOP (az LSTM 44,2 MFLOP-ja és
   az önfigyelem korábban kimaradt a számlálásból). A 283 009 paraméter és a 7. táblázat helyes.
3. **3.4, utolsó bekezdés**: a megvalósított pontfelhő ablakonként 64 × 5 = 320 érték (1 280 B),
   nem frame-enként 80 × 64 × 5. A sűrű bemenet (36 864 érték) így kb. 115-ször nagyobb, a
   „nagyságrendileg azonos” állítást át kell írni.
4. **8. táblázat, F sor és az utána álló bekezdés**: az F ág most az egyesített adathalmazon,
   azonos protokollal fut (F1, F2), a [PÓTOLNI] megjegyzés feloldható. Érdemes a Ciso, E5, E6 és I
   ágakat is felvenni a táblázatba.
5. **3.9 (iii) és (iv)**: a foldonkénti kalibráció (R1) és a szcenárió-csoportosítás (R2) már
   futtatható; a korlátok bekezdése az eredményekkel kiegészíthető.
6. **2. táblázat [PÓTOLNI]**: az adcRecord.cfg alapján kezdőfrekvencia 58 GHz, meredekség
   160 MHz/µs. A 256 mintás felvétel a 13,1 µs-os rámpába 25 Msps mellett fér bele (63 kihagyott
   minta + 256 minta = 12,8 µs), így a mintavételezett sávszélesség kb. 1,64 GHz, a
   távolságfelbontás kb. 9,2 cm. A mintavételi frekvencia következtetett érték, a TI
   dokumentációjával érdemes megerősíteni.