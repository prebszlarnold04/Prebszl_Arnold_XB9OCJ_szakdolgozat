# CPD – Repository változásnapló & főbb fájlok áttekintése

## Fájlok összefoglalása (try1 branch)

- **data_splitter.py**: Train/val adatszétválasztás, kategóriák, mappastruktúra kialakítás.
- **extractor.py**: CFAR és RCS adatkinyerés, fájlfeldolgozás, címkézés.
- **label_parser.py**: Zóna- és gyerek/felnőtt címkézés.
- **shared_backbone_architecture.py**: PyTorch fő architektúra, tanítási pipeline, late fusion, többzónás kimenetek.
- **test_evaluation.py**: Modell kiértékelés, metrikák számítása, vizualizációk.

---

## Részletes elemzés: shared_backbone_architecture.py

A fájl a CPD projekt központi, PyTorch-alapú neurális hálózati architektúráját és a hozzá kapcsolódó adatfeldolgozási, képzési pipeline-t tartalmazza.  
A főbb pontok:

### Fő komponensek és szerkezet

- **HierarchicalZoneHead**
  - Egy zóna (autóülés) adatain futtatott hierarchikus fej, amely predikálja:
    - Foglaltság: van-e valaki a zónában?
    - Életjel: élő entitás-e?
    - Gyermek-felnőtt besorolás: a jelen lévő személy gyerek-e?
    - Életkor regresszió: a becsült életkor (és annak varianciája)
  - Mindezek lineáris, főként sigmoid outputokat alkalmazó layer-ekkel.

- **Encoder architektúrák**
  - **PointNetEncoder**: A CFAR pontfelhő adatokra optimalizált (spatial/pointcloud) encoder.
  - **MLPEncoder**: Az RCS (vektoros) összegzések feldolgozására.
  - (LSTM, CNN – alternatív/bemutató célra jelen vannak, de a fő pipeline-ban nem használtak.)
  - Ezek lehetővé teszik, hogy a bemeneti adatok (radar + RCS) mindkét modalitásban hatékonyan, párhuzamosan feldolgozásra kerüljenek.

- **UnifiedSharedDetector**
  - Két külön branch: CFAR adatok → PointNet, RCS adatok → MLP.
  - Late fusion: a high-level feature-ök összefűzése (`torch.cat`) után egy közös lineáris réteg.
  - Cross-zone attention: multi-head self-attention réteg zónák között (információcsere az ülőhelyek között).
  - 7 darab HierarchicalZoneHead – minden ülés/zóna saját predikciót ad.
  - Forward metódus: mindkét adatág feldolgozása, fusion, attention, majd predikció minden zónára.

### Dataset-kezelés

- **FolderBasedCPDDataset**
  - Külön train/val könyvtárszerkezetben kezeli a CFAR és RCS numpy fájlokat.
  - Automatizált előfeldolgozás: pontok száma kiegyenlítése, hibás/hiányos adatok nullázása, címkézés (label_parser integráció).
  - Minden sample: input tensorok (cfar, rcs) + sikeres zóna/batch-level targetek.
  - Kimenet: (inputs, targets), igény szerint fájlnév is visszaadható kiértékeléshez/debughoz.

### Tréning pipeline

- **train_model**
  - AdamW optimalizáló, LR scheduler (ReduceLROnPlateau)
  - Átlagolt veszteség (loss) minden zónán, hierarchikus módon: foglaltság, életjel, gyermek, életkor.
  - Külön kezel validációs adathalmazt.
  - Legjobb modellt elmenti (`cpd_model_weights.pth`), tanulási görbét is logolja (`training_history.json`).

### Veszteségfüggvények

- **hierarchical_loss**
  - Többlépcsős hierarchia: foglaltság (BCE), gyermek/személyiség (weighted BCE), életkor (MSE).
  - Fókusz: a gyermekek jelenlétének tévedését erősebben bünteti.
  - Maszkolással csak releváns zónákban számol a veszteséggel.

---

## Változásnapló



### 2026-05-26
- try1 branch README.md leíró fájl létrehozva
 
## 2026-06-04
- **refactor:** az architektúra újratervezése kettős-ágú térbeli és időbeli (temporal) kódolókkal

  A modell már nem csak a CFAR + RCS jellemzőkre támaszkodik, hanem integrálja egy időbeli kódolót (LSTM) az életjel/fázis adat feldolgozásához. Ez lehetővé teszi a térbeli foglaltság és a dinamikus életjel kinyerés szétválasztását, ezt követi a késői fúzió (late fusion) és hierarchikus kapuzás (gating).

  **Főbb változások a shared_backbone_architecture.py-ban:**
  
  - **TemporalEncoder hozzáadása:** Új modul az LSTM-alapú időbeli analízishez, amely az FFT/Doppler jeleket feldolgozza (1 dimenzió → 32 neuron)
  - **PointNetEncoder kiterjesztése:** A térbeli kódoló most 4 csatornát dolgoz fel (x, y, z, RCS) a pontfelhő adatokból
  - **HybridCPDFusionModel:** Új fő modell amely:
    - Közvetlen fúziót végez a spatial (64) + temporal (32) = 96 feature-ből
    - LSTM feldolgozást alkalmaz a zónák közötti dinamikára
    - Multi-head attention (self-attention) zónák között az információcsere optimalizálásához
    - Zóna-specifikus és globális fejeket tartalmaz az előrejelzéshez
---
## 2026-06-09
- **shared_backbone_architecture.py:** új, finomított loss függvény, a train modelt és a  FolderBasedCPDDataset-et hozzáillesztettem az új model logikához

- **test_evaluation.py:** az értékelési rész kiegészítése és pontosítása, hogy jobban illeszkedjen az új modellkimenetekhez.
## 2026-06-16
- **shared_backbone_architecture.py:** modell inferencia optimalizálása, memória-hatékonyság javítása,  WeightedRandomSampler hatékonyabb fájl válogatásra, adat-augmentáció alkalmazása train fázis során
- **extractor.py:** inputok kibővítése doppler-sebességgel és távolsággal, fájlok újraextraktálása
## 2026-07-02
- PointNetEncoder és TemporalEncoder frissítése a jelkinyerés egyszerűsítéséhez.
- HybridCPDFusionModel javítása a térbeli és időbeli adatok jobb kezeléséhez külön kódolókkal a geometriai és kinetikai ágakhoz.
- Késői fusion jellemzőkre és zónák közötti cross-attention mechanizmusok implementálása a javított előrejelzésekhez.
- Veszteségfüggvények módosítása focal loss-t tartalmazó foglaltság és gyermekbesoroláshoz.
- FolderBasedCPDDataset módosítása az új bemeneti alakzatok és jellemzők kezeléséhez.
- Tanítási és kiértékelési scriptek frissítése az architektúra és adatstruktúra változásainak tükrözéséhez.
## 2026-07-08
- A `test_evaluation.py` fájl `evaluate_model` függvényéből kikerült a gyermek/felnőtt osztályozás, így az értékelés most kizárólag a foglaltság detektálására épül.
- A konfúziós mátrix vizualizációja ehhez igazodva módosult, és már csak a foglaltság felismerés eredményeit jeleníti meg.
- Bevezetésre kerültek az alábbi kiértékelési metrikák: accuracy,  recall, precision és F1-score.
- Megjelent a `vizualize_cfar.py` segédscript, amely `.npy` fájlokban tárolt radar pontadatok megjelenítésére szolgál, hogy lássám a rarad pontos elhelyezkedését az autóbán, ami segít a zóna határok beállításához és a x,y koordináták maszkolásához.
- Összességében a módosítások egyszerűsítették a kiértékelést, és erősebben a foglaltságdetektálásra helyezték a hangsúlyt.
## 2026-07-22
 - **refactor:** kettős architektúra implementációjának bevezetése és a tanítás/kiértékelés frissítése
   - Új, ideiglenes  dual-architektúrás modell hozzáadva: `shared_backbone_dual_architecture_test.py`.
   - A dataset osztály frissítve, hogy kezelni tudja az új bemeneti paramétereket és struktúrát.
   - A tanítási és kiértékelési scriptek módosítva a új modell és dataset használatához.
   - Veszteségfüggvény javítva: súlyozott loss a foglaltság-előrejelzésekhez.
   - Tanulási görbe ábrázolás és kiértékelési metrikák frissítve.
   - Ezen változtatásokkal( adatextrakció megváltoztatása, modell logikájának átírása) a kutatásban feltűnően jobb eredményeket sikerült elérni.
   
## 2026-08-18
   -wandb használatának bevezetése a metrikák és súlyok konnyebb lekovetése és későbbi effektívebb finomhangolása érdekében
## 2026-09-01
- **refactor/tuning:** a liveness és spatial ágak paraméterszáma és rétegszáma növelve lett, a max-pooling helyére GAP (global average pooling) került, ami a metrikák átmeneti javulását okozta.
- Mindkét ág encoder-e kiegészítéseken és javításokon esett át, miközben a hierarchikus zóna-fejek egyszerűsítve lettek.
- Több iterációban történt próbálkozás a hiperparaméterek finomhangolására és az architektúra javítására.
- a saját mérések későbbi feldolgozására létrehoztam különböző algoritmusok(pl.:fileaggregator.py, generate_pseudo_dataset.py)
## 2026-9-11
**Kódbeli változások**

- Range-Angle Map (RAM) Integráció: A korábbi egydimenziós vagy sűrű RDM helyett egy fejlett, 3D FFT alapú Távolság-Szög hőtérkép biztosítja a Spatial ágon a jármű belsejében a precíz bal/jobb oldali zóna-megkülönböztetést.

- 64 pontos Zero-Padding: A virtuális antennák adatait szoftveres Sinc-interpolációval 64 pontos felbontásra szélesítve a konvolúciós rétegek számára optimális, sima térbeli gradiensek jöttek létre.

- Időbeli Háttérkivonás (Clutter Removal): Az ablakon belüli statikus karosszéria-visszaverődések dinamikus kiszűrése, kiegészítve a 0–10 közötti távolság-bineknél jelentkező Tx-Rx áthúzások kíméletlen némításával.

- Logaritmikus Kompresszió és Zajküszöb: A dB skálára konvertált és alsó zajszinttel (dB floor) szűrt bemenetek stabilizálták a hálózat dinamikatartományát, eltüntetve az üres kabinok véletlenszerű reflexiós pontjait.

- Robust Liveness Stream: Z-score alapú, torzítatlan normalizálás az LSTM-alapú légzésfigyelő ágon a valós idejű mikromozgások torzításmentes rögzítéséért.

- Új vizuaizáló szkript bevezetve, amivel az előfeldolgozott adc jeleket lehet ellenőrzini.

- Új konfuziós mátrix és learing curve vizualizáló


**Elért eredmények:** 
- A validációs adatokon a modell összesített pontossága (Accuracy) stabilan eléri a 95%-os küszöböt.

- A térbeli szögfelbontás bevezetésével a korábbi 44%-os Precision a legjobb konfigurációknál 60–75% közé emelkedett, drasztikusan visszaszorítva a bal/jobb szimmetriából adódó "Ghost" (fals pozitív) hibákat.
- A gyermekvédelmi  szempontból kritikus Recall érték továbbra is kiemelkedő, 85–90% feletti tartományban mozog, minimalizálva a False Negative eseteket.

- A finomított adat-előállítás teljesen megszüntette a korábbi gradiens-instabilitást és a tanulási görbe oszcillációját, kiegyensúlyozott és robusztus tanítási folyamatot eredményezve.

## 2026-09-19

- **Zóna-ROI modell (cpd_model_zone.py, calibrate_zones.py):** a calibrate_zones.py az egyszemélyes, nyugodt felvételekből (C06/C07/C09) ROI-maszkokat (zone_map.npz) állít elő az 5 ülésre; a modell ezekre a maszkokra pooling-ol.
- **label_parser_zala.py újraírva a valós CSV-hez:** pontos fejléc-ellenőrzés; a szerepkódok kampányonként feloldva (régi: P/D/C → human/dummy/child_seat, új: H/D/O → human/dummy/object). A gyerekülés külön kód marad (CPD szempontból a legfontosabb negatív kontroll), de a Live_* és N_Object szempontjából nem élőnek számít. 
- **train_cpd.py (teljesen új tanítási és kiértékelési pipeline, a korábbi verziót leváltja):**
  - Két üzemmód: `--baseline` (fizikai baseline torch nélkül: a kinyert feature-készlet mennyire választja el az élő és nem élő jeleneteket) és alapértelmezetten a DL modell csoportos keresztvalidációja.
  - Címkék a `labels_windows.csv`-ből (label_parser_zala.py), 5 zóna (D, FP, RL, RC, RR); a mindig nulla Z6/Z7 kimenetek megszűntek.
  - Csoportos (felvétel/jelenet szerinti) 5-fold CV a datahandler.py-val: egy jelenet variánsai (pl. c07/c10/c13) nem szivárognak át a train és teszt közé, és minden ablak pontosan egyszer kerül tesztbe (out-of-fold), ami 33 felvételnél megbízható képet ad.
  - A normalizálási statisztika csak a train foldból számolódik, az early stopping belső validációs csoporton fut; a kiegyensúlyozás `pos_weight`-tel és zóna-súlyozással történik (WeightedRandomSampler helyett), így a ritka ülések ugyanannyit nyomnak, mint a leggyakoribb RR. A pozitív példa nélküli zónát nem tanítja csupa negatívra.
  - Modellválasztás: `zone` (ZoneROICPD, zone_map.npz ROI-maszkokkal) vagy `legacy` (CoreDualBranchCPD); adataugmentáció (időtükrözés, erősítés-jitter, range shift, zaj), kapcsolható `--no-aug`-gal.
  - Metrikák zónánként és összesítve (mikro/makró F1, recall, precision, AUROC, specificity), plusz a projekt szempontjából kritikusak: ülés-lokalizációs pontosság a többségi alapszinthez képest, jelenet-szintű AUROC, valamint a téves élő-riasztás aránya a kemény negatívokon (dummy, gyerekülés, üres autó).
  - Kimenet: out-of-fold előrejelzések és riportok a `runs/cv_run` mappába; a wandb naplózás opcionális (`use_wandb` a configban, `--no-wandb` mindig kikapcsolja).
- **datahandler.py:** fold-képzés, belső validációs split, normalizálási statisztika és a CPDWindowDataset (npz betöltés) a pipeline alatt.
**Elért eredmények (runs/cv_run, out-of-fold):**
- Ülés-lokalizációs pontosság egyszemélyes ablakokon: 92,5% (a leggyakoribb ülést tippelő alapszint: 35,7%).
- Jelenet-szintű AUROC (élő vs. nem élő): 0,983; tárgy-zónán mért legnagyobb téves riasztási arány: 7,2%.
- A hátul bal (RL) zóna mind a 238 egyszemélyes ablakban hibátlan; a leggyakoribb tévesztés a vezető (D) és az első utas (FP) ülés között van.
- Új konfúziós mátrix artifact készült a futtatás eredményeiből, amely itt érhető el: https://claude.ai/artifact/SZarCjj629EatqozoFvNFX

## 2026-09-24
- **Zónánkénti küszöbhangolás (`tune_threshold`, train_cpd.py):** kipróbáltuk a fold saját validációs halmazán zónánként külön F1-optimalizált küszöböt keresni (a közös 0,5 helyett), de a jelenlegi adatmennyiség és modell mellett ez **nem működőképes**: a belső validációs halmaz zónánként túl kevés pozitív ablakot tartalmaz ahhoz, hogy a hangolt küszöb megbízható legyen, ezért a hangolás inkább túltanul a fold validációjára, mint valódi javulást hozna a teszten. A funkció a kódban megmaradt (kikapcsolható/bekapcsolható a `--tune-threshold` argumenttal), de alapértelmezetten `tune_threshold=False`, amíg nagyobb adatmennyiség vagy stabilabb modell mellett újra nem érdemes megvizsgálni.

## 2026-09-30
**Kódbeli változások**

- **ONNX exportálás és élő inferencia-csomag (export_onnx.py, onnx_infer.py, live_pipeline.py, watch_folder.py, cpd_dashboard.html):** a mérési géphez nem kell a teljes torch/CUDA telepítés, csak `onnxruntime` + `numpy`.
  - `export_onnx.py`: egy tanított `ZoneROICPD` checkpointot hordozható `.onnx` fájllá alakít; a kalibrált `zone_map.npz` bele van sütve a gráfba (a `ROICrossAttention`/`ROIPool` saját bufferként tárolja), tehát a célgépre a modell forráskódja sem kell. Exportálás után automatikusan validál: ugyanazon a bemeneten összeveti a PyTorch és az ONNX Runtime kimenetét, és jelzi, ha a max eltérés túl nagy (`> 1e-4`).
  - `onnx_infer.py`: egyetlen ablak kiértékelése az exportált `.onnx` modellel (ugyanazzal a normalizálással, mint a `datahandler.py`), több modellből ensemble-predikcióval.
  - `live_pipeline.py`: gördülő-ablakos élő inferencia-csomagoló; a `aggregated_dataset_extractor.py` DSP-függvényeit importálja közvetlenül (nem másolja újra), így az élő feldolgozás bitre pontosan megegyezik az offline kinyeréssel.
  - `watch_folder.py`: a rögzítés végén megjelenő nyers ADC-fájlokat automatikusan figyeli, integritást ellenőriz (a mintaszámnak pontosan a frame-méret többszörösének kell lennie), lefuttatja a modellt gördülő ablakokkal, és CSV-be + `latest.json`-ba írja az eredményt.
  - `cpd_dashboard.html`: függőség nélküli, helyi HTML oldal, ami a `watch_folder.py` `latest.json`-ját jeleníti meg valós időben (`python -m http.server` mellett, internet nélkül is működik).
- **Zóna-kereszteződés kezelése (cpd_model_zone.py):** az `analyze_errors.py` hibaelemzése szimmetrikus szivárgást mutatott ki D↔FP és RC↔{RL,RR} között (a téves pozitívok 90-95%-ánál épp a szomszéd zónában ült valaki) — ez a ROI-k fizikai átfedéséből és a konvolúció megosztott receptív mezejéből fakad. Két új mechanizmus kezeli: `ZoneSelfAttention` (alapból bekapcsolva, a zóna-tokenek egy kis self-attention réteget kapnak a fej előtt) és az opcionális `ROICrossAttention` (`--roi-mode cross_attn`), ahol a kemény ROI-maszk helyett minden zóna tanulható query lesz, a kalibrált maszk csak additív prior.
- **calibrate_zones.py hibajavítás:** a zónatérkép-kalibráció egyszemélyes jelöltjeit korábban egy `Meas_ID in ['c06','c07','c09']` szűrő válogatta, ami kizárólag a régi (2026_07) kampányra illeszkedett; mivel minden zónára volt legalább egy ilyen régi felvétel, a hibás szűrő csendben soha nem esett vissza a helyes ágra, és az új (2026_09) kampány 10-12 egyszemélyes felvétele zónánként figyelmen kívül maradt. Az új, kampányfüggetlen szűrés (`Behaviour == 'static'`) mindkét séma alatt helyesen a nyugodtan ülő, egyszemélyes felvételeket válogatja.
- **train_cpd.py:** kemény-negatív felsúlyozás (`hard_neg_neighbor_weight`, `hard_neg_object_weight`) a szomszédban ülős és a tárgy-jelenlétes negatív ablakokra, zónánkénti visszaskálázással, hogy a több szomszéddal rendelkező zónák ne vegyék el a hangsúlyt; a kimeneti mappa és minden CSV neve mostantól tartalmazza a futás seedjét (`runs/cv_run/<seed>/...`), így több seed egymás mellett futtatható; a wandb-naplózás a makró accuracy/precision/recall/F1-re, a zónánkénti oszlopdiagramra, a zónánkénti PR-görbékre és az ülésenkénti lokalizációs konfúziós mátrixra van szűkítve.
- **analyze_errors.py (új):** a keresztvalidáció hibáinak szétszálazása — honnan jönnek a téves pozitívok (szomszéd zóna vs. üres kocsi), mely felvételek adják a hibák zömét, mennyit hozna a zónánkénti küszöbhangolás. Ez a szkript azonosította a fenti D↔FP / RC↔{RL,RR} szivárgást, ami közvetlenül a `cpd_model_zone.py` és a `calibrate_zones.py` javításaihoz vezetett.
- **pool_threshold.py (új):** a foldonként külön hangolt küszöb (`thresholds_fold{k}.json`) zónánként 0,15-0,33 szórást mutatott, több érték a keresési tartomány szélén (0,05) ragadt be — ez motiválta ezt a szkriptet, ami az ÖSSZES fold validációs predikcióját egybefűzve (a teszt-ablakok bevonása nélkül) egyetlen, közös per-zóna küszöböt keres, és bootstrap-mintavétellel megmutatja, mennyire stabil ez a választás.
- **visualize_attention.py (új):** a `ROICrossAttention` tényleges (adatfüggő) figyelmét veti össze a kalibrált zóna-priorral, checkpointból.
- **make_demo_sample.py (új):** rövid, N frame-es minta kivágása egy teljes `data.txt`-ből demózáshoz, hogy ne kelljen a több száz MB-os teljes felvételt küldeni.
- **aggregated_dataset_extractor.py:** a kézi címkejavítási hack (`LABEL_CORRECTIONS`, `apply_corrections`) eltávolítva, mert arra már nincs szükség.
- **Takarítás:** a régi, duplikált szkriptek (extractor.py, extract_dual.py, label_parser.py, data_splitter*.py, shared_backbone*.py, test_evaluation*.py) és az elavult vizualizációs PNG-k törölve, mivel a train_cpd.py/datahandler.py/cpd_model_zone.py pipeline teljesen leváltotta őket.

**Elért eredmények (runs/cv_run/43, out-of-fold, a legutóbbi teljes futásból)**
- Makró accuracy 96,3%, makró F1 89,1% (precision 87,9%, recall 91,0%).
- Jelenet-szintű AUROC (élő vs. nem élő) 98,7%, zónánkénti átlagos AUROC 97,9%.
- Ülés-lokalizáció egyszemélyes ablakokon 94,8%.
- Tárgy-zónán mért legnagyobb téves riasztási arány 5,7%.
- Az `export_onnx.py` minden exportnál automatikusan összeveti a PyTorch és az ONNX Runtime kimenetét ugyanazon a bemeneten, és `1e-4` feletti eltérésnél figyelmeztet; ténylegesen exportált `.onnx` fájl és mért eltérés-érték egyelőre nincs a repóban, ez a validálás lefuttatásra vár.
