# Kísérletek: protokoll, ágak és eredmények

A dokumentum a szakdolgozat kísérleteit foglalja össze: milyen protokollon futottak, melyik ág mit
változtat a D alapmodellhez képest, és mik lettek a végleges eredmények. Minden ág ugyanazon a
protokollon fut: 5-fold StratifiedGroupKFold, seed 42-46, azonos metrikák és kimeneti formátum. Az
alapmodell a D (ZoneROICPD: cross_attn, β = 6,0, önfigyelem, kemény negatív súlyozás 3/2).

## 1. Fájlok

| Fájl | Szerep |
|---|---|
| `train_cpd.py` | a D tanítási ciklusa és metrikái; a kísérleti kód erre épül |
| `cpd_model_zone.py` | a ZoneROICPD (D) modell |
| `cpd_model.py` | a korábbi CoreDualBranchCPD (B ág) |
| `exp_arms.py` | az ágak egyetlen nyilvántartása, a D-től való eltérésként megadva |
| `exp_train.py` | egy (ág, seed) futás: konfiguráció, tanítás, OOF-predikciók, summary.json, erőforrásmérés |
| `exp_data.py` | protokoll-foldok, R1 (foldonkénti zónatérkép), R2 (szcenárió-csoportok), rövid ablak, pontfelhő- és hibrid-adathalmaz |
| `exp_metrics.py` | önálló metrikák az OOF CSV-kből (a train_cpd definícióival azonosak) és jelenetszintű metrikák |
| `cpd_model_zone_exp.py` | a ZoneROICPD ablációs változata (E3, E5, I1-I4) |
| `cpd_model_pointcloud.py` | F1, F2: PointNet-lite, zónánkénti pooling |
| `cpd_model_hybrid.py` | H1: a D és az F zónatokenjeinek fúziója az önfigyelem előtt |
| `extract_pointcloud.py` | CA-CFAR a resp_power térképeken, K = 64 pont, információvesztés-mérés |
| `plot_pointcloud_check.py` | ellenőrző ábra a pontfelhő-kinyeréshez |
| `hybrid_oof.py` | H0: a D és egy olcsó ág késői fúziója és kaszkádja a kész OOF-predikciókból |
| `bootstrap_csoport.py` | felvételcsoport-szintű bootstrap a fő ágakra és fúziókra |
| `run_experiments.py` | ágak × seedek futtatója, folytatható |
| `aggregate_results.py` | összesítés: ágankénti átlag ± szórás (CSV és Markdown), zavar- és lokalizációs mátrixok |
| `check_runs.py` | régebbi D-futások konfigurációjának ellenőrzése és átvétele |
| `tests/` | 78 teszt: egységtesztek, szintetikus adathalmaz, végponttól végpontig füstpróba |

## 2. Az egységes protokoll

* **A seed vezérel mindent.** A fold-felosztás véletlenmagja maga a seed (`--fold-seed-mode seed`),
  a belső validációs leválasztásé `seed + k`, az inicializálásé és az augmentációé foldonként
  `seed + 1000·k`. Azonos seed mellett minden ág ugyanazt a felosztást kapja
  (`tests/test_protocol.py`), és egy megszakított, majd folytatott futás bitre ugyanazt adja.
  A korábbi `train_cpd.py` fix 42-es fold-seeddel dolgozott; a régi viselkedés a
  `--fold-seed-mode fixed` kapcsolóval érhető el.
* **Adat:** 106 felvétel, 1631 nyolcmásodperces ablak, 99 felvételcsoport. Osztályonként: Living 75
  felvétel (1115 ablak), Object 27 (441), Empty 4 (75). Az egyszemélyes ablakok száma 868.
* **Kimenet minden ágon azonos sémájú:** `oof_predictions.csv` (Filename, Recording, Group, Fold,
  Dataset, Scene_Class, Live_*, Seat_*, p_D … p_RR, p_scene); az A ágnál a zónaoszlopok üresek. A
  `summary.json` a teljes feloldott konfigurációt, a konfiguráció hash-ét, a paraméterszámot, a
  metrikákat és az erőforrásokat tartalmazza.

### Metrikák

* *Egység:* egy ablak (80 frame, 8 s) egy zónára vonatkozó döntése. A jelenetszintű metrikáknál is
  ablak az egység; a felvételszintű `Scene_Class` (Living / Object / Empty) csak címke.
* *Küszöb:* fix 0,5. A tesztfold nem vesz részt a küszöb- vagy modellválasztásban, a korai leállás a
  belső validációs csoportokon dönt. Az AUROC és a lokalizáció küszöbfüggetlen.
* *Poolozás:* a metrikák a seedenként összegyűjtött out-of-fold predikciókból készülnek, nem a
  foldonkénti értékek átlagából.
* *± érték:* a seedek közötti szórás (ddof = 1, n = 5). Minden seed ugyanazt az ablak- és
  felvételhalmazt használja, ezért ez a tanítás és a felosztás véletlenségét méri, nem az
  adatmintavételét. Az adatmintavételi bizonytalanságot a csoportszintű bootstrap adja (4.6).

| Mérőszám | Definíció | Megjegyzés |
|---|---|---|
| Mikro-F1 | a zónákon poolozott TP/FP/FN-ből | a fő zónaszintű mérőszám |
| Makro-recall | a zónánkénti recall átlaga | |
| Specificitás (zóna) | TN / (TN + FP) a poolozott cellákon | nem azonos a jelenetszintű specificitással |
| Lokalizáció (kiegyens.) | egyszemélyes ablakokon a legnagyobb valószínűségű zóna egyezik-e a valódival, a zónánkénti találati arány átlaga | véletlen szint 0,20 |
| Jelenet-AUROC | van-e élő ember a járműben; pontszám = a zónavalószínűségek maximuma | az A ág ezen mérhető össze a többivel |
| Legrosszabb zóna tárgy-FP | zónánként a tárgyas, bábus vagy gyerekülés-zónák pozitív aránya, a zónák maximuma | szomszédzóna-áthallást is mér, felfelé torzít |
| Jelenet tárgy-FP | az Object jelenetek ablakainak aránya, ahol a jelenetpontszám ≥ 0,5 | |
| Szomszédzóna-téves | nem élő zóna téves pozitív aránya, ha a szomszédos ülésen élő ember ül | |

**Erőforrások.** Paraméter: a tanítható paraméterek száma. FLOPs: `FlopCounterMode` és az LSTM
analitikus költsége (1 MAC = 2 FLOP). Eval módban a PyTorch figyelmi rétegei fuzionált kernelt
hívnak, amit a számláló nem lát, ezért a számlálás train módban, `no_grad` mellett fut. CPU-idő: eval
mód, 1 szál, batch = 1, 3 bemelegítés után 20 mérés mediánja, ágankénti egyetlen mérés; az értékek
terhelésfüggők, a kis különbségek zajnak tekintendők. A pontfelhős ágaknál a CA-CFAR pontkinyerés
ideje (kb. 1,6 ms) külön szerepel. A sűrű térképek előállítása minden ágnak közös, ezért egyik
időben sincs benne.

## 3. Az ágak

| Ág | Változtatás a D-hez képest | Kapcsolók (exp_train) |
|---|---|---|
| A | jelenetszintű logisztikus regresszió 6 kézi jellemzőn | `--arm A` |
| B | CoreDualBranchCPD, bemenet spatial + liveness | `--arm B` |
| C | kemény ROI-pooling, önfigyelem és kemény negatív nélkül (kumulatív) | `--roi-mode pool --no-self-attention --no-hard-neg` |
| Ciso | csak a kemény ROI-pooling | `--roi-mode pool` |
| D | alapmodell | |
| E1 | önfigyelem nélkül | `--no-self-attention` |
| E2 | kemény negatív súlyozás nélkül (a zónánkénti kiegyensúlyozás marad) | `--no-hard-neg` |
| E3 | BiLSTM helyett transzformátor-kódoló, szinuszos pozíciókódolással | `--temporal transformer` |
| E3np | E3 pozíciókódolás nélkül | `--arm E3np` |
| E4_β | zóna-prior erőssége, β ∈ {0; 1,5; 3; 6; 12} (E4_6 = D) | `--cross-attn-bias β` |
| E5 | időbeli modul helyett időátlag | `--temporal mean` |
| E6_T′ | T′ ∈ {20; 40; 60} frame tanításkor és kiértékeléskor | `--crop-frames T′` |
| E6x_T′ | mint E6, de csak a spatial bemenettel | `--arm E6x_20` |
| I1-I4 | bemenetek: spatial / +resp_power / +resp_ratio / csak légzési zónastatisztikák | `--inputs ...` |
| F1, F2 | CFAR-pontfelhő, PointNet-lite (F2: + zónák közötti önfigyelem) | `--arm F1` |
| H1 | a D és az F zónatokenjeinek fúziója egy modellben | `--arm H1` |

Robusztussági változatok (bármely ágra): R1 `--r1` foldonkénti zónatérkép csak tanítóadatból; R2 `--r2`
szigorúbb csoportosítás (a 2026_09 kampányban a csak légzésszámban eltérő felvételek egy csoportba
kerülnek). A futások külön könyvtárba kerülnek (`D_R1`, `D_R2`, `D_R1_R2`).

### Megvalósítási részletek

* **E3.** A ZoneROICPD eredeti transzformátor-ága pozíciókódolás nélküli, így a frame-sorrendre
  érzéketlen halmazmodell. Az E3 ezért szinuszos pozíciókódolást kap; az eredeti változat az E3np.
* **E5.** A kereszt-figyelem kimenetét a meglévő vetítés frame-enként 96 dimenzióra képezi, ezeket a
  T tengely mentén átlagolja. Ez pontosan a BiLSTM helyére lép; a token mérete (96 + 48 = 144) nem
  változik, a paraméterszám a BiLSTM 56 064 paraméterével csökken.
* **E6 korlátja.** A rövid ablak csak a spatial térkép időtengelyét vágja, újrakinyerés nélkül. A
  légzéstérképek és a statikus háttér levonása a teljes 80 frame-ből készül, ezért az E6 eredménye
  optimista. Az E6x ezt kerüli meg: csak a spatial bemenetet használja.
* **I1-I4.** Az elhagyott bemenethez nem készül normalizálási statisztika; a token mérete igazodik
  (I1: 96, I2/I3: 144, I4: 48).
* **ZoneROICPDExp = ZoneROICPD.** Alapkapcsolókkal a kísérleti modell paraméterei, inicializálása és
  kimenete azonos az eredetivel (teszt), így minden abláció pontosan egy változtatás.
* **F ág, pontfelhő.** CA-CFAR a resp_power térképen, elevációnként, a range-azimut síkon; előre
  rögzített paraméterekkel (védőcellák 1 × 1, tanulócellák 3 × 2, N = 54, Pfa = 10⁻³, α = 7,37, azaz
  8,7 dB), hangolás nélkül, így foldfüggetlen és szivárgásmentes. A K = 64 legerősebb pont marad;
  pontonként távolság, azimut, eleváció, teljesítmény és resp_ratio (64 × 5 = 320 érték, 1280 B, a
  sűrű bemenet kb. 1/115-e). Sebességjellemző nincs, mert a lánc zérus-Doppler kiemelésű. Zónához
  rendelés a legnagyobb maszksúly szerint.
* **H0** (`hybrid_oof.py`): tanítás nélkül, a kész OOF-predikciókból. Átlag-fúzió zónánként, illetve
  kaszkád, amelyben az olcsó ág jelenetpontszáma kapuz, és a D csak az átengedett ablakokon fut. A
  kapuküszöb foldonként az olcsó ág belső validációs predikcióiból jön (a validációs élő ablakok r
  hányada jusson át), tesztcímke nélkül. A D+D kontroll két eltérő seedű D átlaga (seed s és s + 5).
* **H1-döntési szabály** (előre rögzítve): a H1 tanítása akkor indokolt, ha az átlag-fúzió páros
  javulása a D-hez képest a mikro-F1-ben vagy a lokalizációban nagyobb a D seedszórásánál, és a seedek
  legalább 80%-ában pozitív.
* **H1** (`cpd_model_hybrid.py`): a D zónatoken-útvonala (önfigyelem és fej nélkül) és az F
  zónatokenje zónánként összefűzve, vetítve (288 → 144), majd a D-vel azonos önfigyelem és közös fej.
  Augmentációnál a pontfelhő ugyanazt a range-eltolást és erősítést kapja, mint a sűrű térkép.

## 4. Eredmények

Minden érték out-of-fold, seed 42-46, átlag ± seedszórás, küszöb 0,5. A D a 47-51-es seedeken is
lefutott, és ott kissé másképp teljesített (lokalizáció kb. 0,94 a 0,909 helyett), ezért az
összevetések mindig a 42-46-os D-hez párosítva készültek.

### 4.1 Fő ágak

| Ág | Mikro-F1 | Lokalizáció | Jelenet-AUROC | Paraméter | FLOPs | CPU (ms) | Bemenet (B) |
|---|---|---|---|---|---|---|---|
| A | – | – | 0,988 ± 0,001 | 7 | – | – | 278 016 |
| D | 0,870 ± 0,025 | 0,909 ± 0,019 | 0,987 ± 0,007 | 283 009 | 0,625 G | 59,9 | 147 456 |
| I4 | 0,760 ± 0,008 | 0,913 ± 0,007 | 0,999 ± 0,000 | 24 481 | 0,30 M | 1,5 | 24 576 |
| F1 | 0,627 ± 0,012 | 0,719 ± 0,009 | 0,884 ± 0,009 | 60 881 | 1,68 M | 1,1 + 1,6 CFAR | 1 280 |
| F2 | 0,664 ± 0,017 | 0,741 ± 0,021 | 0,922 ± 0,009 | 228 353 | 3,35 M | 1,6 + 1,6 CFAR | 1 280 |
| H1 | 0,885 ± 0,020 | 0,905 ± 0,036 | 0,992 ± 0,006 | 371 585 | 0,627 G | 68,2 + 1,6 CFAR | 148 736 |

Az A ág jelenetszintű mutatói a D-hez képest: jelenet-F1 0,957 a 0,975-tel szemben, érzékenység 0,934
a 0,966-tal szemben, téves riasztás tárgyas jeleneten 0,038, üres jeleneten 0,032. A szétválasztás
(AUROC) tehát azonos, a különbség a fix küszöbön az A alacsonyabb érzékenységéből jön. A hat
jellemző közül a `resp_ratio_at_top` önmagában is kb. 0,99-es AUROC-ot ad.

### 4.2 Ablációk

| Ág | Mikro-F1 | Lokalizáció | Jelenet-AUROC | Paraméter | FLOPs |
|---|---|---|---|---|---|
| B | 0,851 ± 0,019 | 0,898 ± 0,039 | 0,994 ± 0,003 | 281 413 | 0,638 G |
| C | 0,863 ± 0,023 | 0,913 ± 0,041 | 0,991 ± 0,003 | 106 897 | 0,493 G |
| Ciso | 0,860 ± 0,026 | 0,914 ± 0,034 | 0,988 ± 0,007 | 274 369 | 0,494 G |
| E1 | 0,861 ± 0,024 | 0,907 ± 0,040 | 0,983 ± 0,013 | 115 537 | 0,623 G |
| E2 | 0,869 ± 0,020 | 0,920 ± 0,025 | 0,991 ± 0,005 | 283 009 | 0,625 G |
| E3 | 0,877 ± 0,022 | 0,916 ± 0,022 | 0,989 ± 0,005 | 301 729 | 0,652 G |
| E3np | 0,872 ± 0,011 | 0,897 ± 0,033 | 0,993 ± 0,005 | 301 729 | 0,652 G |
| E4_0 | 0,878 ± 0,020 | 0,916 ± 0,024 | 0,994 ± 0,006 | 283 009 | 0,625 G |
| E4_1.5 | 0,870 ± 0,013 | 0,909 ± 0,022 | 0,987 ± 0,010 | 283 009 | 0,625 G |
| E4_3 | 0,877 ± 0,019 | 0,914 ± 0,023 | 0,985 ± 0,009 | 283 009 | 0,625 G |
| E4_12 | 0,875 ± 0,017 | 0,909 ± 0,032 | 0,989 ± 0,012 | 283 009 | 0,625 G |
| E5 | 0,869 ± 0,030 | 0,907 ± 0,032 | 0,989 ± 0,006 | 226 945 | 0,581 G |
| E6_20 | 0,876 ± 0,016 | 0,920 ± 0,021 | 0,992 ± 0,005 | 283 009 | 0,158 G |
| E6_40 | 0,872 ± 0,013 | 0,916 ± 0,016 | 0,988 ± 0,011 | 283 009 | 0,314 G |
| E6_60 | 0,866 ± 0,021 | 0,904 ± 0,040 | 0,987 ± 0,010 | 283 009 | 0,469 G |
| E6x_20 | 0,866 ± 0,019 | 0,907 ± 0,023 | 0,991 ± 0,005 | 185 185 | 0,157 G |
| E6x_40 | 0,864 ± 0,020 | 0,903 ± 0,038 | 0,990 ± 0,008 | 185 185 | 0,312 G |
| E6x_60 | 0,868 ± 0,022 | 0,895 ± 0,032 | 0,988 ± 0,006 | 185 185 | 0,468 G |
| I1 | 0,869 ± 0,028 | 0,897 ± 0,049 | 0,982 ± 0,010 | 185 185 | 0,624 G |
| I2 | 0,870 ± 0,023 | 0,903 ± 0,026 | 0,988 ± 0,010 | 282 817 | 0,625 G |
| I3 | 0,876 ± 0,009 | 0,909 ± 0,027 | 0,990 ± 0,006 | 282 817 | 0,625 G |

A B, az E4_0 és az E6_20 sora a 10 seed (42-51) átlaga, a többi az 5 seedé (42-46). Páros t-próba
és Holm-korrekció után (177 teszt) egyik abláció sem különbözik szignifikánsan a D-től. Öt
seed mellett ez annyit jelent, hogy a hatás nem választható el a tanítás véletlenségétől, nem azt,
hogy az elemek egyenértékűek.

A 2 s-os, csak spatial bemenetű E6x_20 a D költségének kb. negyedével (0,157 G FLOPs) nem tér el
kimutathatóan a D-től.

### 4.3 Robusztusság

| Változat | Mikro-F1 | Lokalizáció | Jelenet-AUROC |
|---|---|---|---|
| D | 0,870 ± 0,025 | 0,909 ± 0,019 | 0,987 ± 0,007 |
| D_R1 | 0,868 ± 0,023 | 0,923 ± 0,023 | 0,989 ± 0,005 |
| D_R2 | 0,850 ± 0,024 | 0,925 ± 0,017 | 0,991 ± 0,008 |
| D_R1_R2 | 0,855 ± 0,020 | 0,924 ± 0,025 | 0,991 ± 0,006 |
| I4_R1 | 0,745 ± 0,009 | 0,884 ± 0,018 | 0,998 ± 0,001 |

A jelenetszint robusztus. A zónaszintű mikro-F1 R2 alatt kb. 0,02-vel, a 2026_09 kampányon kb.
0,03-mal csökken, vagyis az alap felosztás a közel ismétlődő felvételek miatt kissé optimista. Az R1
hatása elhanyagolható, a globális zónatérkép tehát nem okoz érdemi szivárgást. Tartalékzónára az R1
alatt egyetlen foldban sem volt szükség. Az R2 alatti eltérő foldok miatt ezek nem páros összevetések.

Kampányonként a D mikro-F1-e 0,939 (2026_07) és 0,836 (2026_09). A kampányközi romlás minden
térképes ágat érint, a légzéstérképes I4-et nem.

### 4.4 Késői fúzió és kaszkád (H0, D+D kontroll)

| Módszer | Mikro-F1 | Lokalizáció | Jelenet-AUROC | Költség (D = 1) |
|---|---|---|---|---|
| D | 0,870 ± 0,025 | 0,909 ± 0,019 | 0,987 | 1,00× |
| D+F1 átlag | 0,872 ± 0,018 | 0,925 ± 0,018 | 0,992 | 1,003× |
| D+F2 átlag | 0,874 ± 0,018 | 0,932 ± 0,021 | 0,992 | 1,005× |
| D+I4 átlag | 0,887 ± 0,019 | 0,954 ± 0,018 | 0,997 | 1,00× |
| D+D átlag (kontroll) | 0,894 ± 0,013 | 0,942 ± 0,020 | 0,993 | 2,00× |
| D+I4 kaszkád, r = 1 | 0,868 ± 0,024 | 0,903 ± 0,023 | 0,995 | 0,675× FLOPs |

* A H0-szabály teljesült (D+I4 és D+F2 lokalizáció), ezért a H1 tanítása elindult. A D+D kontroll
  csak ezután készült, és kiderült belőle, hogy a fúziós javulás nagy része általános ensemble-hatás:
  két D átlaga legalább annyit javít, mint a D+F2.
* A D+I4 lokalizációs javulása (+0,045) nagyobb a D+D-énél (+0,032), de a különbség nem szignifikáns:
  a csoportszintű bootstrap intervalluma [−0,009; 0,044].
* Kaszkád: az I4 kapuval r = 1 mellett a D az ablakok 67,4%-án fut, a mikro-F1 0,868 marad. r < 1
  esetén a mikro-F1 gyorsan romlik (r = 0,90: 0,832). Az F2 kapu alig szűr (88% átengedés), az F1
  egyáltalán nem.
* A D hibáinak kb. fele olyan cellán van, ahol az olcsó ág helyes (F2: 0,49, I4: 0,51). A
  hibakorreláció (phi) D-F2 0,29, D-I4 0,32, D-D 0,51.

### 4.5 Modellen belüli fúzió (H1)

| Változat | D Mikro-F1 | H1 Mikro-F1 | Δ Mikro-F1 (+) | D lok. | H1 lok. | Δ lok. (+) |
|---|---|---|---|---|---|---|
| alap | 0,870 | 0,885 | +0,016 (4/5) | 0,909 | 0,905 | −0,005 (2/5) |
| R1 | 0,868 | 0,876 | +0,007 (4/5) | 0,923 | 0,935 | +0,012 (3/5) |
| R2 | 0,850 | 0,873 | +0,023 (5/5) | 0,925 | 0,930 | +0,005 (3/5) |
| R1+R2 | 0,855 | 0,854 | −0,001 (3/5) | 0,924 | 0,924 | −0,000 (2/5) |

* Egyik változat sem teljesíti az előre rögzített szabályt, és egyik sem szignifikáns. A lokalizáció
  nem javul.
* A H1 a lokalizációban mindhárom késői fúziónál gyengébb (D+F2: −0,028, D+I4: −0,049, D+D: −0,037).
* A hatás a nehezebb 2026_09 kampányra és az FP, RC zónára koncentrálódik. A D-H1 hibakorreláció
  0,59-0,62, magasabb a D-D-énél.
* A H1_R1_R2 seed 42-es futása kiugróan gyenge (mikro-F1 0,793); a hivatalos érték ezzel együtt
  számolt, a kizárása utólagos döntés lenne.

### 4.6 Csoportszintű bootstrap

A 99 felvételcsoport 2000-szeres, visszatevéses újramintavételezése, minden ágra ugyanazokkal a
mintákkal; 95%-os percentilis intervallum, a D-hez mért páros különbséggel.

| Ág | Mérőszám | Érték [95% CI] | Különbség a D-hez [95% CI] |
|---|---|---|---|
| D | Mikro-F1 | 0,870 [0,828; 0,904] | |
| D | Lokalizáció | 0,909 [0,834; 0,966] | |
| I4 | Mikro-F1 | 0,760 [0,705; 0,815] | −0,109 [−0,165; −0,051] |
| I4 | Jelenet-AUROC | 0,999 [0,997; 1,000] | +0,012 [0,002; 0,026] |
| F1 | Mikro-F1 | 0,627 [0,576; 0,675] | −0,243 [−0,298; −0,188] |
| F2 | Mikro-F1 | 0,664 [0,608; 0,716] | −0,206 [−0,265; −0,149] |
| H1 | Mikro-F1 | 0,885 [0,849; 0,916] | +0,016 [0,005; 0,028] |
| H1 | Lokalizáció | 0,905 [0,833; 0,958] | −0,005 [−0,027; 0,016] |
| D+I4 | Lokalizáció | 0,954 [0,915; 0,982] | +0,045 [0,009; 0,099] |
| D+D | Lokalizáció | 0,942 [0,886; 0,982] | +0,032 [0,013; 0,058] |

A D-n belüli intervallumok szélessége (mikro-F1 kb. ±0,04, lokalizáció kb. ±0,07) az adatmintavétel
bizonytalanságát mutatja, ami nagyobb a seedszórásnál. A H1 mikro-F1-többlete a bootstrap szerint
pozitív, a seedenkénti páros t-próba szerint viszont nem szignifikáns; a dolgozat ezért közepes-alacsony
bizonyosságú eredményként kezeli.

### 4.7 Kiegészítő elemzések

* **Pontfelhős információvesztés.** Az élő személlyel foglalt zónaablakok 31,4%-ában egyetlen CFAR-pont
  sem esik a valódi ülészónába (hátsó jobb ülés: 53,6% lefedettség). A 64 pontos vágás ebben nem
  játszik szerepet, a vágás előtti detekciókkal is ugyanez az arány; a veszteség a CFAR-küszöbölésből ered.
* **Szomszédzóna-hiba.** A D-ben egy nem élő zóna 8,4%-ban lesz tévesen pozitív, ha a szomszédos
  ülésen élő ember ül, távolabbi foglaltságnál 0,9%-ban, leginkább az FP zónában. Az önfigyelem, a
  kemény negatív súlyozás és a zóna-prior ezt kimutathatóan nem csökkenti (E1: 0,070, E2: 0,099,
  D: 0,084; külön, 34 tesztes Holm-család).
* **Lokalizációs hibák.** A D hibái az első sorban, az I4-éi a hátsó jobb ülésen vannak; ez a D+I4
  fúzió többletének valószínű oka.
* **Mozgó utas.** A D az utast továbbra is észleli, de a lokalizáció romlik; az A élőészlelése
  mozgásnál 0,80-ra, vegyes viselkedésnél 0,70-re esik; a pontfelhős ágaké összeomlik; az I4 nem
  romlik. Kis részhalmazok (7-12 felvétel, mind a 2026_09-ből), próba nélkül.

## 5. Következtetések és bizonyosságuk

| # | Állítás | Bizonyosság |
|---|---|---|
| 1 | Jelenetszintű észleléshez nyugalmi utasnál a légzéstérkép (I4), sőt 6 kézi jellemző (A) is elég | magas (nyugalmi utasra) |
| 2 | Zónalokalizációhoz a sűrű térbeli térkép kell (D 0,870 az I4 0,760-jával és az F 0,63-0,66-jával szemben) | magas |
| 3 | A CFAR-pontfelhő információt veszít; a foglalt zónaablakok 31,4%-ában nincs pont | magas |
| 4 | A pontfelhő a sűrű térkép mellé téve sem ad érdemben hozzá | közepes-magas |
| 5 | A késői fúzió javulásának nagy része ensemble-hatás | magas |
| 6 | A D+I4 lokalizációs többlete nem különböztethető meg az ensemble-hatástól (a D+D-hez mért különbség CI-je [−0,009; 0,044]) | közepes |
| 7 | A H1 a lokalizációt nem javítja, a mikro-F1-et legfeljebb kissé | magas / közepes-alacsony |
| 8 | Az ablációk (B, C, Ciso, E1-E6, E4_β, I1-I3) egyike sem különbözik szignifikánsan a D-től | magas, „nem kimutatható” értelemben |
| 9 | A fő hibaforrás a szomszédos ülés foglaltsága | magas |
| 10 | Az alap felosztás a zónaszinten kissé optimista (R2: −0,02) | közepes-magas |
| 11 | Az I4-kapus kaszkád romlás nélkül megtakarítja a D-futások kb. harmadát | közepes |
| 12 | A kampányközi romlás a térképes ágakat érinti, az I4-et nem | közepes |

## 6. Korlátok és megjegyzések későbbi tesztekhez

* Kevés független egység: 4 üres felvétel, a D és FP zónában 6-6 egyszemélyes felvétel.
* Ágankénti 5 seed; a seedszórás (0,02-0,04) összemérhető a vizsgált hatásokkal. A seedek nem
  független adatminták, ezért a p-értékek csak a tanítás véletlenségére vonatkoznak.
* Csak felnőtt élő célpont, egy jármű (Toyota Prius), egy radarpozíció.
* Az I4 és a B többnyire a 30 epochos korlátig tanul, esetleg alultanított.
* Az E6 légzéstérképe a teljes 8 s-ból készül; ezt csak az E6x kerüli meg.
* R2 és R1+R2 alatt nincs I4- és D+D-kontroll.
* A kaszkád kapuküszöbe a korai leállásra is használt validációs halmazból jön.
* A H1 nincs külön hangolva, a D hiperparamétereit örökli.

## 7. Futtatás

```
# tesztek (szintetikus adaton, kb. 1 perc)
python -m pytest tests -q

# pontfelhő-kinyerés és ellenőrző ábra (a futtató hiány esetén maga is elvégzi)
python extract_pointcloud.py --npz-dir "<NPZ>"
python plot_pointcloud_check.py --npz-dir "<NPZ>" --out pointcloud_check.png

# füstpróba a valódi adaton: minden ág, 1 fold, 1 epoch
python run_experiments.py --npz-dir "<NPZ>" --smoke

# a teljes kísérlet, folytatható; részletekben is indítható
python run_experiments.py --npz-dir "<NPZ>"
python run_experiments.py --npz-dir "<NPZ>" --arms D,C,Ciso,E1,E2

# robusztusság és hibrid
python run_experiments.py --npz-dir "<NPZ>" --arms D --r1 --r2
python run_experiments.py --npz-dir "<NPZ>" --arms H1

# összesítés, késői fúzió, bootstrap
python aggregate_results.py --root runs/exp
python hybrid_oof.py --root runs/exp --cheap F2,I4,F1
python bootstrap_csoport.py --B 2000
```

Egyedi kombináció: `python exp_train.py --arm D --seed 42 --npz-dir "<NPZ>" --roi-mode pool --no-hard-neg`.
A `run_experiments.py --list` kiírja az összes ágat, a `--dry-run` a feloldott konfigurációkat. Egy
D-futás (5 fold) GPU-n kb. 5-10 perc.

