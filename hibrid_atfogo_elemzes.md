# Sűrű-ritka hibrid (H0, H1): átfogó elemzés

Állapot: 2026-10-19, az összes tervezett futás után. Minden szám 5 seed (42–46) átlaga, a ± a seedek
közötti szórás (ddof = 1). Fix 0,5-ös küszöb, poolozott out-of-fold predikciók. A páros különbség
seedenként azonos felosztáson számolt (H1 − D), a „+" oszlop azt mutatja, hány seedben pozitív.

Forrásfájlok: `runs/exp/_hybrid/` (`h0_*`, `dd_control*`, `h1_compare_*`, `h1_breakdown.md`),
`runs/exp/_aggregate_out/results_by_arm.md`, futási naplók: `runs/exp/_hybrid/_logs/`,
elemző szkriptek: `runs/exp/_hybrid/_scripts/`.

---

## 1. Röviden

1. **A pontfelhő modellen belüli hozzáadása (H1) a D-hez képest kicsi, következetlen javulást ad.**
   Mikro-F1: +0,016 (alap), +0,007 (R1), +0,023 (R2), −0,001 (R1+R2). A lokalizáción gyakorlatilag
   nem javít (−0,005 … +0,012). Az előre rögzített döntési szabályt egyik változat sem teljesíti.
2. **A H1 nem jobb az olcsóbb, tanítás nélküli késői fúzióknál.** Az alap felosztáson a D+D
   (két D-modell átlaga) és a D+I4 (D + légzéstérképes ág) átlag-fúziója Mikro-F1-ben azonos vagy
   jobb, lokalizációban egyértelműen jobb (D+I4: +0,049 a H1-hez képest, 5/5 seedben).
3. **A legérdekesebb jel a szigorú (R2) felosztáson látszik:** ott a H1 Mikro-F1-előnye +0,023,
   mind az 5 seedben pozitív, és a H1 seedek közötti szórása feleakkora (0,010 vs 0,024). A
   javulás főleg a nehezebb 2026_09 kampányból jön (+0,034, 5/5). Ez az R1+R2 változaton viszont
   nem ismétlődik meg, ezért nem tekinthető megerősítettnek.
4. **Mérnöki következtetés:** ha a cél a pontosság, egy második sűrű modell vagy az I4 hozzáfűzése
   (késői fúzió) többet ér, mint a pontfelhő beépítése; a CFAR-pontfelhő a sűrű térkép mellett
   kevés új információt hordoz. A H1 költsége a D-ével közel azonos (0,627 vs 0,625 GFLOP), de
   +31% paraméter és kb. +5–10 ms CPU-idő.

## 2. A futások lefolyása

| Futás | Időtartam | Eredmény | Megjegyzés |
|---|---|---|---|
| Tesztek (`pytest`) | 76 s | 78 sikeres | új teszt: `test_dataset_gain_matches_dense` |
| H0 (`hybrid_oof.py --cheap F2,I4,F1`) | néhány perc | kész | tanítás nélkül, a kész OOF-okból |
| D+D kontroll | néhány perc | kész | D seed 42–46 párban 47–51-gyel |
| `H1` | 21,7 perc | 5/5 sikeres | – |
| `H1 --r1` | 22,6 perc | 5/5 sikeres | seed 43: legrosszabb zóna tárgy-FP 0,153 (a D_R1-nél is magas) |
| `H1 --r2` | 21,5 perc | 5/5 sikeres | – |
| `H1 --r1 --r2` | 22,5 perc | 5/5 sikeres | seed 42 kiugróan gyenge (Mikro-F1 0,793), lásd 6. pont |

Hiba, NaN vagy figyelmeztetés a naplókban nem volt. Minden futás a szokásos
`run_experiments.py` futtatóval készült, azonos protokollal, mint a korábbi ágak.

## 3. H0: késői fúzió és a D+D kontroll (alap felosztás)

| Módszer | Mikro-F1 | Lokalizáció | Jelenet-AUROC | Max. tárgy-FP |
|---|---|---|---|---|
| D | 0,870 ± 0,025 | 0,909 ± 0,019 | 0,987 ± 0,007 | 0,066 ± 0,015 |
| D+F2 átlag-fúzió | 0,874 ± 0,018 | 0,932 ± 0,021 | 0,992 ± 0,004 | 0,034 ± 0,015 |
| D+I4 átlag-fúzió | 0,887 ± 0,019 | 0,954 ± 0,018 | 0,997 ± 0,001 | 0,042 ± 0,019 |
| D+D átlag-fúzió (kontroll) | 0,894 ± 0,013 | 0,942 ± 0,020 | 0,993 ± 0,006 | 0,060 ± 0,016 |
| D+I4 kaszkád, r = 1 | 0,868 ± 0,024 | 0,903 ± 0,023 | 0,995 ± 0,003 | 0,058 ± 0,022 |

- A H0-szabály szerint a H1 tanítása indokolt volt (D+I4 és D+F2 lokalizáció teljesítette).
- A D+D kontroll megmutatta, hogy a fúziós javulás nagy része puszta ensemble-hatás: két D átlaga
  Mikro-F1-ben +0,024 (5/5), lokalizációban +0,032 (5/5). Az F2 tehát nem ad többet, mint egy
  második D. Az I4 lokalizációs többlete (+0,045) a D+D-t is meghaladja, és az I4 költsége a D-ének
  kb. 2%-a.
- Kaszkád D+I4 (r = 1): a D az ablakok 67%-án fut, FLOPs 0,675×, a Mikro-F1 változatlan.

## 4. H1 a D-vel szemben, mind a négy változatban

| Változat | D Mikro-F1 | H1 Mikro-F1 | Δ (+) | D lok. | H1 lok. | Δ (+) | D jelenet-AUROC | H1 jelenet-AUROC | D max. tárgy-FP | H1 max. tárgy-FP |
|---|---|---|---|---|---|---|---|---|---|---|
| alap | 0,870 ± 0,025 | 0,885 ± 0,020 | +0,016 (4/5) | 0,909 | 0,905 | −0,005 (2/5) | 0,987 | 0,992 | 0,066 | 0,067 |
| R1 | 0,868 ± 0,023 | 0,876 ± 0,018 | +0,007 (4/5) | 0,923 | 0,935 | +0,012 (3/5) | 0,989 | 0,990 | 0,085 | 0,082 |
| R2 | 0,850 ± 0,024 | 0,873 ± 0,010 | +0,023 (5/5) | 0,925 | 0,930 | +0,005 (3/5) | 0,991 | 0,995 | 0,078 | 0,061 |
| R1+R2 | 0,855 ± 0,020 | 0,854 ± 0,036 | −0,001 (3/5) | 0,924 | 0,924 | −0,000 (2/5) | 0,991 | 0,996 | 0,093 | 0,078 |

Seedenkénti Mikro-F1-különbségek (H1 − D):

| Változat | 42 | 43 | 44 | 45 | 46 | páros t-próba p |
|---|---|---|---|---|---|---|
| alap | +0,010 | +0,025 | −0,023 | +0,052 | +0,014 | 0,27 |
| R1 | −0,007 | +0,004 | +0,004 | +0,019 | +0,016 | 0,20 |
| R2 | +0,052 | +0,023 | +0,032 | +0,006 | +0,001 | 0,07 |
| R1+R2 | −0,065 | −0,010 | +0,043 | +0,008 | +0,019 | 0,96 |

- Összevonva a 20 párt: átlag +0,011, 16/20 pozitív (előjelpróba p = 0,012, t-próba p = 0,074).
  A négy változat **nem független** (azonos seedek, az R1 csak a zónatérképet cseréli), ezért ez az
  összevont próba optimista; a változatonkénti p-értékek egyike sem szignifikáns.
- **A H0-ban használt döntési szabály a H1-re alkalmazva** (javulás > a D seedszórása és ≥ 80%
  pozitív seed): egyik változat sem teljesíti. A legközelebb az R2 áll (+0,023 vs 0,024 szórás, 5/5).
- A jelenetszint mindenhol telített (AUROC 0,99 felett); a H1 itt +0,001…+0,005-tel jobb, ami
  gyakorlatilag nem számít.
- A legrosszabb zóna tárgy-FP három változatban kisebb a H1-nél (−0,003 … −0,017), az alapban
  változatlan; a seedek közötti szórás (0,03–0,04) mellett ez sem megbízható.
- Hibakorreláció (phi) D és H1 között 0,59–0,62, magasabb, mint D és egy második D között (0,51):
  a H1 hibái erősen átfednek a D hibáival, vagyis a H1 lényegében a D-re épül.

## 5. H1 a késői fúziókkal szemben (alap felosztás)

| Összevetés (H1 − …) | Mikro-F1 | Lokalizáció | Jelenet-AUROC | Max. tárgy-FP |
|---|---|---|---|---|
| D+F2 átlag-fúzió | +0,011 (3/5) | −0,028 (0/5) | +0,000 | +0,033 (rosszabb) |
| D+I4 átlag-fúzió | −0,002 (2/5) | −0,049 (0/5) | −0,005 | +0,025 (rosszabb) |
| D+D átlag-fúzió | −0,009 (1/5) | −0,037 (1/5) | −0,001 | +0,007 |

A modellen belüli fúzió tehát a lokalizációban mindhárom késői fúziónál gyengébb, és még a
pontfelhős késői fúziónál (D+F2) is. Egy lehetséges ok: a késői fúzió két, egymástól függetlenül
tanult modellt átlagol (ensemble-hatás), míg a H1 egyetlen modell, amelyben a sűrű ág dominál.

**Utólagos, tájékoztató összevetés (nem előre tervezett):** a H1+I4 átlag-fúziója az alap
felosztáson Mikro-F1 0,895 ± 0,016, lokalizáció 0,945 ± 0,033, max. tárgy-FP 0,038; R1 alatt
(H1_R1+I4_R1) 0,888 / 0,959 / 0,054. Ez a legjobb Mikro-F1 az összes vizsgált módszer közül, de
a D+D-től (0,894) nem különböztethető meg, és utólag választott kombináció, ezért a dolgozatban
legfeljebb megjegyzésként szerepelhet.

## 6. Kampányonkénti és zónánkénti bontás

**Kampányonként (Mikro-F1, H1 − D):**

| Változat | 2026_07 (könnyebb) | 2026_09 (nehezebb) |
|---|---|---|
| alap | +0,005 (3/5) | +0,020 (4/5) |
| R1 | −0,009 (1/5) | +0,015 (4/5) |
| R2 | +0,002 (2/5) | **+0,034 (5/5)** |
| R1+R2 | −0,006 (2/5) | +0,001 (3/5) |

A 2026_07 kampány telített (Mikro-F1 kb. 0,94–0,95), ott a H1 nem segít. A javulás szinte
kizárólag a 2026_09 kampányból jön, ahol a D a leggyengébb (0,80–0,84).

**Zónánként (zóna-F1, H1 − D):** a legnagyobb és legkövetkezetesebb javulás az **FP** (első utas)
zónában van: +0,041 (alap), +0,056 (R1, 5/5), +0,032 (R2), +0,029 (R1+R2); a **RC** (hátsó közép)
zónában is pozitív mind a négy változatban (+0,013 … +0,036). Az RC a leggyengébb zóna (D: 0,73–0,81),
ezért itt a pontfelhő pontosabb helyzetinformációja segíthet. A D, RL, RR zónákban a különbség
változó előjelű.

**A H1_R1_R2 seed 42 kiugrás:** Mikro-F1 0,793 a D_R1_R2 ugyanezen seedjének 0,858-ával szemben;
a visszaesés négy zónában egyszerre jelentkezik (D, FP, RC, RR −0,07…−0,10), a foldok közül a
2–4. a gyenge (0,72–0,79). A jelenetszint rendben van (AUROC 0,997). Ez inkább egy instabil
tanításra vagy egy kedvezőtlen fold-felosztásra utal, mint rendszerszintű hibára. A seed 42
nélkül az R1+R2 különbség +0,015 lenne (3/4 pozitív), ami az alap változathoz hasonló; a seed
kizárása azonban utólagos döntés volna, ezért a hivatalos szám a −0,001 marad.

## 7. Költség

| Ág | Paraméter | FLOPs | CPU-idő | CFAR | Bemenet |
|---|---|---|---|---|---|
| D | 283 009 | 0,625 G | 59,9 ms | – | 147 456 B |
| H1 | 371 585 | 0,627 G | 64,7–68,2 ms | 1,6 ms | 148 736 B |
| D+I4 átlag-fúzió | 307 490 | 0,625 G | 61,4 ms | – | 147 456 B |
| D+D átlag-fúzió | 566 018 | 1,25 G | ~120 ms | – | 147 456 B |

A D+I4 késői fúzió költsége gyakorlatilag a D-é, pontossága a H1-nél jobb vagy azonos. A D+D a
duplájába kerül. (A CPU-idő egyetlen, terhelésfüggő mérés.)

## 8. Következtetések és bizonyosságuk

| Állítás | Bizonyosság | Indoklás |
|---|---|---|
| A jelenetszintű észleléshez a pontfelhő nem kell | magas | mindenhol 0,99 feletti AUROC, a különbségek ezredesek |
| A H1 a lokalizációban nem javít a D-hez képest | magas | 4 változat, −0,005 … +0,012, kb. fele-fele előjel |
| A H1 a lokalizációban gyengébb a késői fúzióknál | magas | 0/5, 0/5, 1/5 pozitív seed az alap felosztáson |
| A H1 a Mikro-F1-ben kissé javít a D-hez képest | közepes–alacsony | 16/20 pozitív pár, de egyik változat sem szignifikáns, R1+R2-n nincs hatás |
| A javulás a nehezebb kampányra és az FP/RC zónára koncentrálódik | közepes | mind a négy változatban azonos irány az FP és RC zónán |
| A H1 a szigorúbb (R2) felosztáson jobban általánosít | alacsony | csak az R2-n látszik (5/5), az R1+R2-n nem; nincs D+D kontroll R2 alatt |
| A CFAR-pontfelhő a sűrű térkép mellett kevés új információt hordoz | közepes–magas | H0 (F2 ≈ második D), H1 (kis hatás), a hibák erősen korrelálnak |

## 9. Korlátok és nyitott kérdések

- Csak 5 seed változatonként; a seedek közötti szórás (0,02–0,04) összemérhető a hatásokkal.
- Az R2/R1+R2 alatt nincs I4- és D+D-kontroll (a D_R2-nek csak 5 seedje van), ezért nem tudni,
  hogy az R2-es H1-előny több-e, mint egy ensemble-hatás.
- Többszörös összehasonlítás: a teljes, 177 tesztes családon (minden ág a D-vel, H0 fúziók, D+D;
  `runs/exp/_extra/paired_tests_vs_D.md`) Holm után egyik H1- és fúziós javulás sem szignifikáns.
- A H0 döntési szabálya a D seedszórását használja, nem a páros különbség szórását; a kaszkád
  küszöbe a korai leállásra is használt validációs halmazból jön (enyhén optimista).
- A H1 az `az_shift` augmentációt nem kezeli (alapértéke 0, a mostani futásokat nem érinti).
- A H1 hiperparamétereit nem hangoltuk (a D beállításait örökli, `sparse_dropout = 0`); egy
  hangolt H1 jobb lehet, de ez a mostani kérdésen (ad-e a pontfelhő hozzá információt) nem változtat.
- Nyitott: D+D és D+I4 kontroll R2 alatt (5 további D_R2 seed és I4_R2 kellene) – csak akkor
  érdemes, ha az R2-es általánosítási állítás a dolgozatban szerepelni fog.

## 10. Ajánlás a dolgozathoz

- A H1-et **negatív/semleges eredményként** érdemes közölni: a pontfelhő modellen belüli
  beépítése nem javítja a lokalizációt, és nem éri el a tanítás nélküli késői fúziók szintjét.
- A H0 + D+D kontroll a módszertani szempontból értékesebb rész: megmutatja, hogy a fúziós
  javulás nagyrészt ensemble-hatás, és hogy ezt kontroll nélkül könnyű félreértelmezni.
- A D+I4 késői fúziót (és a kaszkádot) érdemes gyakorlati javaslatként kiemelni: a D költségén a
  legjobb lokalizáció (0,954), a kaszkád pedig a D-futások harmadát megtakarítja romlás nélkül.
- Az R2-es H1-eredmény (+0,023, 5/5, kisebb szórás) legfeljebb óvatos megfigyelésként szerepeljen.
