# 44 — surrDAMH nad HyperQueue: rešerše proveditelnosti (2026-11-24)

Rešerše, nic nebylo implementováno ani spuštěno. Stav HyperQueue (HQ) k 2026-11-24:
verze 0.27.0 (2026-10-19), licence MIT, aktivně vyvíjeno.

## 0. Co není ověřeno

- Nic nebylo vyzkoušeno na clusteru; HQ nebylo nainstalováno ani spuštěno.
- Odhady rozsahu kódu (řádky) a pracnosti (čas) jsou odhady z četby kódu, ne měření.
- Odeslání úlohy do HQ *zevnitř* běžící úlohy (řetězec jako HQ úloha, který sám
  zadává vyhodnocení modelu) není v dokumentaci HQ popsáno; úloha dostává `$HQ` a
  `HQ_ACCESS_KEY`, takže to pravděpodobně jde, ale je to nepodporovaný vzor.
- Plný text článku o HQ v SoftwareX se nepodařilo otevřít; čísla o výkonu jsou z
  dokumentace a z disertace J. Beránka (2024).
- „Data layer“ HQ (přímý přenos dat mezi úlohami, PR #896, experimentální) nebyl v
  aktuálním stromu ani dokumentaci nalezen; nepočítat s ním.
- Cena sestavení řešiče (např. síť v dolfinx) nebyla měřena; rozhoduje o variantě B.

## 1. Závěr

| Otázka | Odpověď |
|---|---|
| Je to možné? | Ano, ale jen pro část knihovny: HQ se hodí jako náhrada **solver poolu** (vyhodnocení plného modelu). |
| Nahradí HQ kompletně MPI komunikaci? | **Ne.** HQ je plánovač úloh, nemá žádný kanál pro zprávy mezi úlohami ani zpět k zadavateli (kromě notifikací do 1 KiB, které se neukládají). Verzi bez MPI lze napsat, ale komunikaci pak nesou soubory nebo vlastní sokety, HQ jen rozmísťuje procesy. |
| Co by byly joby? | Přirozená jednotka: **jedno vyhodnocení plného modelu = jedna úloha** (task) v jednom otevřeném jobu. Řetězce a kolektor jako úlohy jen ve variantě bez MPI (dlouho běžící úlohy). |
| Náročnost? | Solver pool nad HQ: asi 300–500 řádků včetně testů. Verze zcela bez MPI: asi 1500–2500 řádků + náhrada MPI testů (`tests/mpi/`, 4356 řádků) + důkazy o zachování chování. |

Doporučení (jen z hlediska latence): pro model ~1 s HQ jako solver pool nepřináší
nic (režie na úlohu je srovnatelná s modelem; řešič v procesu sampleru je lepší).
Varianta B má smysl pro modely od desítek sekund, pro paralelní řešiče, nebo tam,
kde nefunguje `MPI_Comm_spawn`.

**Doplněno po upřesnění autorky (§7):** cílem jsou alokace, které se snadno získají
(krátké, málo uzlů), a jediná GPU pro trénování sítě. To mění hodnocení: hlavní
přínos není v HQ jako solver poolu, ale v **oddělení kolektoru od MPI** (soubory)
a v **dělení běhu na krátké úseky**; HQ je pak vhodné lepidlo pro dvě fronty
(qcpu + qgpu). Doporučený postup je v §7.4.

## 2. Co HQ umí a neumí (podstatné pro surrDAMH)

- **Architektura:** server (typicky na login uzlu) + workery na výpočetních uzlech,
  TCP, klíče v adresáři serveru na sdíleném souborovém systému. `hq alloc add slurm`
  sám zadává alokace. Jeden staticky linkovaný binární soubor, bez práv správce.
  Na Karolině a Barboře `ml HyperQueue`; IT4I ho doporučuje pro kapacitní výpočty.
- **Job / task:** job obsahuje úlohy; pole úloh, závislosti, **otevřené joby**
  (úlohy lze přidávat za běhu: `hq job open`, `hq submit --job <id>`), zdroje
  (CPU, GPU, paměť, obecné), časové limity, priority.
- **Režie:** dokumentace udává ~0,1 ms na úlohu v plánovači; spuštění nejkratšího
  procesu na Karolině ≥ 0,5 ms. Pro úlohy ≥ 100 ms je celkový čas do 5 % od ideálu.
  **Python-funkce jako úloha startuje nový interpret**: desítky ms, s těžkými importy
  (torch, dolfinx) sekundy.
- **Python API:** stále označené jako experimentální. `Job.function` (cloudpickle)
  **zahazuje návratovou hodnotu** (issue #715, otevřené); výsledky je nutné psát do
  souborů. Z Pythonu nejsou dostupné otevřené joby, pole úloh ani notifikace —
  každý `submit()` zakládá nový job. Plná funkčnost je jen v CLI (`hq submit`,
  `hq job wait`, `--output-mode=json`, formát deklarován jako nestabilní).
- **Tok dat:** žádný kanál úloha ↔ úloha ani úloha → zadavatel. Jen stdin, proměnné
  prostředí, soubory; `--stream` sbalí stdout, ale spolehlivě až po konci úlohy.
- **MPI uvnitř úlohy:** jednouzlový MPI program v úloze s `--cpus` bez omezení.
  Víceuzlové úlohy (`--nodes N`, `HQ_NODE_FILE`, uvnitř `srun`/`mpirun`) jsou
  označené jako experimentální.
- **Odolnost:** při ztrátě workeru se úloha spustí znovu od začátku jinde (počítadlo
  pádů, výchozí 5). Zastavení serveru zabije běžící joby; žurnál obnoví joby, ne
  spojení workerů.
- **Zaměření:** vývojáři výslovně uvádějí, že HQ je stavěné na propustnost, ne na
  latenci a interaktivní komunikaci (issue #715).

## 3. Současná MPI komunikace v surrDAMH

| Kanál | Kdo ↔ kdo | Četnost | Citlivost na latenci |
|---|---|---|---|
| Vyhodnocení modelu | sampler → pool → potomek → pool → sampler (blokující) | jednou na vyhodnocení plného modelu | **vysoká** — řetězec čeká |
| Snímky | sampler → kolektor (`isend`) | asi jednou na vyhodnocení | nízká |
| Předání evaluátoru | kolektor ↔ sampler (žádost / odpověď; v režimu `file` jen token) | po každém přijatém evaluátoru | nízká (zpoždění jen stárne surrogát) |
| Konec etapy | samplery mezi sebou (`Allgather` statistik a stavu návrhu, `Barrier`) | jednou za etapu | synchronizační, vzácné |
| Start / konec / `Abort` | všechny ranky | jednou | — |

Surrogát (včetně gradientů) se vyhodnocuje přímo v procesu sampleru, bez komunikace.
Řetězec je striktně sekvenční: nikdy není ve frontě víc žádostí než řetězců.

Hranice, kam lze zapojit jiný backend, už existují:

- `ObservationProvider` (`surrDAMH/modules/algorithm_interfaces.py:75`) —
  `set_parameters` / `get_observations`; algoritmy závisí jen na něm.
- `CommunicationWithChild` (`surrDAMH/process_SOLVER.py:48`) — `send_parameters`,
  `is_solved`, `recv_observations`, `terminate`; tvarem přesně „zadej úlohu / zeptej
  se na stav / vyzvedni výsledek“.
- Ne-MPI stavební kameny: `evaluator_transfer="file"`, `run_sampling_local`,
  soubory pro pokračování (`last_sample/`, `carry_over/`).

## 4. Varianty

### A. HQ jen jako spouštěč (žádná změna knihovny)

Jedna HQ úloha = celý běh `mpiexec -n N python3 -m mpi4py script.py`.
Užitečné pro kampaně mnoha nezávislých běhů (studie parametrů, opakování se semínky).
Více uzlů na jeden běh vyžaduje experimentální `--nodes`. MPI zůstává celé.

### B. HQ jako solver pool (MPI zůstává mezi samplery a kolektorem)

- **Úloha:** jedno vyhodnocení modelu. Vstup: vektor parametrů (soubor nebo stdin);
  výstup: `[pozorování, solver_tag]` do souboru (atomické přejmenování), sampler nebo
  pool čeká na soubor nebo na `hq job wait`.
- **Dvě provedení:** (B1) ponechat rank poolu a přepsat `CommunicationWithChild` na
  HQ klienta — ostatní role beze změny, ~150–250 řádků + vstupní skript úlohy
  (~80) + přepínač v `Configuration` + testy (~200); (B2) zrušit rank poolu, nový
  `HqObservationProvider` v každém sampleru, ~300–500 řádků s testy.
  `algorithms.py` a kolektor se nemění.
- **Zadávání:** přes CLI (`hq submit --job <otevřený job>` jako podproces), protože
  Python API neumí otevřené joby ani návratové hodnoty.
- **Přínosy:** odpadá `MPI_Comm_spawn`; paralelní řešič dostane vlastní CPU/uzly;
  selhané vyhodnocení se zopakuje místo `Abort` celého běhu; workery lze přidávat
  a ubírat za běhu.
- **Cena:** na každé vyhodnocení start procesu + interpretu + **nové sestavení
  řešiče** (dnes ho potomek sestaví jednou na celý běh) + čekání na soubor na
  sdíleném disku. Reálně desítky ms až sekundy na vyhodnocení.
  Použitelné od modelů v řádu desítek sekund; pro model ~1 s nevýhodné.
- **Pravidlo projektu:** stejné parametry dají stejná pozorování, takže řetězec má
  být bitově shodný s MPI poolem — nutno doložit testem.

### C. Úplně bez MPI

- **Úlohy:** každý řetězec = dlouho běžící úloha (obalený `runner_local`), kolektor =
  dlouho běžící úloha, vyhodnocení modelu = krátké úlohy nebo řešič v řetězci.
- **Komunikace:** vše, co dnes dělá MPI, se musí napsat znovu nad soubory nebo
  sokety: proud snímků, vyžádání evaluátoru (rezervovaný režim `"mpi_pull"`),
  sloučení statistik na konci etapy (souborová bariéra), kontrola konfigurace,
  dohled nad selháním a časovými limity. HQ k tomu nepřispívá ničím kromě umístění
  a restartu procesů.
- **Rozsah:** nahradit `communication.py` (712 řádků), `algorithm_interfaces_mpi.py`
  (223), `process_*.py` (~1075), kostru `core.run_sampling`; semínka dnes závisí na
  ranku. Asi 1500–2500 nových či přepsaných řádků + ekvivalenty MPI testů.
- **Rizika:** mění se četnost přeučování a předávání surrogátu ⇒ jiná míra přijetí
  a přesnost surrogátu; je třeba důkaz pro každou konfiguraci. Dlouhá úloha se po
  ztrátě workeru (časový limit alokace) spustí od začátku — nutné napojit na
  pokračování ze souborů. Souborová synchronizace na sdíleném disku má zpoždění
  (viz §5).

## 5. Zkušenosti jiných (UM-Bridge)

Nejbližší existující řešení je HPC load balancer v UM-Bridge, který přes HQ zadává
vyhodnocení modelu pro UQ:

- Na každý požadavek `hq submit`; job spustí modelový server, zapíše svou URL do
  souboru na sdíleném disku, balancer soubor vyhledá a pošle požadavek po HTTP.
- Loi et al. (arXiv 2503.22645, Hamilton8): ~1 s startu serveru na vyhodnocení;
  režie plánovače až o tři řády nižší než samotný SLURM; předání přes soubor
  selhávalo kvůli zpoždění souborového systému (oprava přes `sync`); doporučují
  trvalé servery.
- Loi, Wille, Reinarz (arXiv 2606.25693): přepsaný balancer s **trvalými modelovými
  servery v poli SLURM jobů, bez HQ**, použitý pro víceúrovňové delayed acceptance
  (tinyDA, 5 řetězců): prostoj ~1 ms, celkem 15,5 h proti 42,8 h.

Poučení pro surrDAMH: u sekvenčních řetězců rozhoduje latence jednoho vyhodnocení,
ne propustnost; „úloha na vyhodnocení“ prohrává s trvalými řešiči, což je to, co
dnešní MPI pool s potomky už dělá. Použití HQ přímo v MCMC kódu nebylo nalezeno.

## 6. Otevřená rozhodnutí

1. Je cílem odolnost a pružnost na clusteru (→ B), nebo odstranění MPI (→ C, a pak
   HQ není podstatná součást)?
2. Jak drahé je sestavení cílového řešiče? Pod ~10 % doby vyhodnocení ⇒ B dává smysl.
3. Je potřeba víceuzlový řešič? Pokud ano, závisí B na experimentální funkci HQ.

## 7. Doplněk: tvar alokací na Karolině (krátké joby, jedna GPU)

### 7.1 Ověření tvrzení „buď jen uzly s GPU, nebo jen bez nich“

| Tvrzení | Stav |
|---|---|
| CPU a GPU uzly jsou v oddělených partitions (`qcpu*` × `qgpu*`), job míří do jedné | ověřeno v dokumentaci IT4I |
| Jeden job nemůže kombinovat oba typy uzlů | **výslovně nikde nenapsáno**; plyne z předchozího. Heterogenní joby Slurmu (`sbatch -p qcpu : -p qgpu`) dokumentace Karoliny nezmiňuje — zda jsou povolené, **nebylo možné ověřit** (vyzkoušet nebo dotaz na support) |
| V `qgpu` se musí brát celé uzly | **neplatí**: výchozí jednotka je 1 GPU = 1/8 uzlu = 16 jader + odpovídající paměť; uzel může sdílet až 8 jobů |

Další ověřená fakta (docs.it4i.cz, stav 2026-11-24):

- Uzly: CPU 720 × 128 jader, 256 GB; GPU 72 × 128 jader, 1 TB, 8 GPU.
- Účtování v uzlohodinách, zvlášť podle typu uzlu: CPU = uzly × čas (vždy celé
  uzly); GPU = počet GPU × čas / 8. Účtuje se alokace, ne využití.
- Limity času (výchozí / max): `qcpu` 24 / 48 h, `qcpu_long` 72 / 144 h (max 20
  uzlů), `qcpu_exp` 1 / 1 h (max 2 uzly na uživatele), `qgpu` 24 / 48 h (max 16
  uzlů), `qgpu_exp` 1 / 1 h (max 1 uzel).
- Vliv délky a velikosti jobu na čekání: pro Slurm na Karolině dokumentace nic
  neuvádí (**neověřeno**; obecně backfill zvýhodňuje krátké a malé joby).

Důsledek pro dnešní surrDAMH (jeden MPI job):

- běh v `qcpu` nemá GPU vůbec;
- běh v `qgpu` dostane 16 jader na každou GPU: např. 128 ranků = celý uzel = 8 GPU,
  z nichž 7 leží ladem a blokuje jiným uživatelům vzácnější zdroj (72 uzlů proti
  720) a čerpá GPU rozpočet projektu.

Potvrzeno v kódu: GPU potřebuje jediný proces — trénování v kolektoru
(`device="cuda"` v `surrogates/torch_perceptron_minibatches.py`); evaluátor v
řetězcích běží vždy na CPU.

### 7.2 Co k tomu nabízí HQ (ověřeno v dokumentaci HQ)

- Jeden server může mít **více alokačních front současně** (např. `-p qcpu` a
  `-p qgpu --gpus 1`); alokace zadává podle aktuální poptávky úloh.
- Úloha s `--resource gpus/nvidia=1` běží jen na workeru s GPU. Úlohy bez požadavku
  na GPU na takový worker mohou spadnout také (odvozeno; lze zabránit vlastním
  zdrojem).
- Parametry front: `--time-limit` alokace, `--backlog`, `--max-worker-count`,
  `--idle-timeout` (výchozí 5 min); úloha s `--time-request` se nespustí na
  workeru, kterému zbývá méně času.
- Úloha přerušená koncem alokace se spustí znovu jinde; při zastavení workeru ze
  známého důvodu se počítadlo pádů nezvyšuje (zda sem patří ukončení Slurmem,
  **neověřeno**).
- Server má běžet na login uzlu (pokyn IT4I). Limity pro dlouhé procesy na login
  uzlu a TCP spojení mezi uzly různých jobů nejsou zdokumentovány (**neověřeno**).

### 7.3 Co to znamená pro návrh

Workery z různých Slurm jobů **nelze spojit jedním MPI komunikátorem**. Kolektor na
GPU uzlu a řetězce na CPU uzlech proto spolu musí mluvit jinak než MPI — soubory
na sdíleném disku. HQ tuto komunikaci neposkytuje, jen oba joby zadá, hlídá a
restartuje. Stavební kameny už existují: `evaluator_transfer="file"` (kolektor →
řetězce), pokračování ze souborů, restart surrogátu.

| Krok | Co přinese | Co je třeba napsat | Odhad |
|---|---|---|---|
| K1. Běh v úsecích | krátké joby (např. 4–12 h místo 48 h) | nic nebo málo: `time_limit` + `continue_sampling`; ověřit, že navázání zachová surrogát a adaptaci | 0–100 řádků + test |
| K2. Kolektor mimo MPI | 1 GPU (1/8 uzlu) místo celých GPU uzlů; řetězce v `qcpu` | snímky do souborů, vyžádání evaluátoru přes soubor, signály start/stop, samostatný proces kolektoru | 500–900 řádků s testy |
| K3. Trénování jako úlohy na vyžádání | GPU alokovaná jen po dobu trénování | navíc ke K2: jedno přeučení = jedna úloha (teplý start z vah) | +150–300 řádků; **mění četnost přeučování** |
| K4. Řešič jako HQ úlohy (varianta B) | pružný počet krátkých jednouzlových alokací pro model; `qcpu_exp` | viz §4 B | 300–500 řádků |
| K5. Řetězce jako samostatné úlohy (varianta C) | libovolný počet malých alokací, žádné MPI | viz §4 C | 1500–2500 řádků celkem (zahrnuje K2) |

Poznámky:

- K1 a K2 jde provozovat i bez HQ (dva `sbatch` skripty, řetězení přes
  `--dependency`). HQ ušetří ruční koordinaci: spustí oba díly, znovu zadá alokace,
  restartuje úseky. Úsek s MPI přes více uzlů by v HQ potřeboval experimentální
  `--nodes`; do 128 ranků stačí jeden uzel a běžná úloha.
- K2 musí ošetřit, že GPU job nastartuje jindy než CPU job (řetězce běží bez
  surrogátu nebo s posledním uloženým, dokud kolektor nepřijde). To je změna
  chování proti dnešnímu blokujícímu čekání na první evaluátor — nutno doložit.
- K4 má smysl jen pro model od desítek sekund (§4 B). Ve spojení s K1 zůstává
  jeden malý dlouhý job (řetězce, většinu času čekají) a mnoho krátkých.
- Cena nevyužité GPU držené po celý běh je 0,125 uzlohodiny za hodinu; K3 se
  vyplatí jen při řídkém přeučování, jinak stačí K2.

### 7.4 Doporučený postup

1. **K1** — vyzkoušet běh v úsecích s dnešním kódem (bez HQ); nejlevnější cesta ke
   krátkým jobům.
2. **K2** — kolektor oddělit od MPI přes soubory; řeší problém s GPU úplně a je to
   zároveň první třetina varianty C.
3. HQ nasadit jako spouštěč nad K1 + K2 (dvě fronty, úlohy „úsek řetězců“ a
   „kolektor“); žádný další kód v knihovně, jen spouštěcí skript.
4. K4 / K5 až podle zkušeností a podle doby vyhodnocení cílového modelu.

Před K2 stojí za to zjistit u supportu IT4I, zda Karolina povoluje heterogenní
joby: pokud ano, jeden MPI job s komponentami `qcpu` + 1 GPU z `qgpu` řeší GPU bez
jakékoli změny kódu (ne však délku jobů).

## 8. Doplněk: řetězce + trénování v jedné GPU alokaci, řešič přes HQ

Dotaz autorky: jedna alokace s GPU po celou dobu, v ní všechny řetězce a trénování;
každé volání řešiče samostatná HQ úloha. **Je to proveditelné; je to varianta B
(§4) s řídicí částí umístěnou v `qgpu`.**

- **Řídicí job (`qgpu`, 1 GPU = 16 jader):** `mpiexec` se samplery a kolektorem
  jako dnes, MPI jen uvnitř jednoho uzlu. Kolektor trénuje s `device="cuda"`.
  Žádná změna protokolu mezi samplery a kolektorem.
- **Řešič:** místo ranku poolu s potomky HQ klient (B1), nebo
  `HqObservationProvider` v každém sampleru (B2). Úlohy běží na workerech v `qcpu`
  (fronta HQ s krátkým limitem, případně `qcpu_exp`), parametry tam a pozorování
  zpět přes soubory na sdíleném disku. 300–500 řádků s testy.
- **Omezení:**
  - max 48 h na `qgpu` ⇒ delší běh navázat pokračováním (K1);
  - 16 jader na GPU: více než ~15 řetězců znamená sdílení jader (snesitelné, pokud
    řetězce většinu času čekají na řešič a čekání nebude aktivní smyčka), nebo
    2 GPU = 32 jader;
  - každá úloha znovu startuje proces a sestavuje řešič ⇒ jen pro model od
    desítek sekund;
  - když nejsou workery (čekání ve frontě `qcpu`), řetězce stojí a GPU alokace
    běží naprázdno (0,125 uzlohodiny za hodinu);
  - pád řídicího jobu = konec běhu (zůstanou soubory pro pokračování); pád úlohy
    řešiče HQ zopakuje.
- **Neověřeno:** zadávání úloh HQ klientem z výpočetního uzlu jiného jobu (používá
  stejné spojení na server jako workery, takže by mělo fungovat); zpoždění
  sdíleného disku při předávání výsledků.

## 9. Doplněk: stačí 1/8 GPU uzlu? Lze řídicí část dělit na kratší joby?

**Stačí 16 jader?** Neměřeno. Potřeba jader ≈ 1 (kolektor) + N × podíl času, kdy
řetězec sám počítá (surrogátové pod-řetězce, gradienty) místo čekání na řešič.
Pro model od desítek sekund je ten podíl malý a 16 jader stačí i pro desítky
řetězců; pro levný model nebo dlouhé pod-řetězce (HMC na síti) ne. Podmínky:

- čekání na výsledek řešiče nesmí být aktivní smyčka (dnešní MPI `recv` a smyčky
  s `Iprobe` jádro vytěžují; HQ klient má čekat se `sleep`);
- knihovna nenastavuje počet vláken torch (`set_num_threads` v kódu není) ⇒ při
  sdílení jader nastavit `OMP_NUM_THREADS=1`;
- paměť 1/8 uzlu je asi 128 GB, pro řetězce a trénování dostatečná.

**Dělení na kratší joby:**

| Co | Jak | Stav |
|---|---|---|
| Celá řídicí část v úsecích | etapy s `time_limit`, další job naváže přes `continue_sampling` (řetězce, semínka, vyladěné návrhy, surrogát) | existuje; chybí jen spouštěcí skript a ověření na clusteru |
| Trénování zvlášť | jedno přeučení = jedna GPU úloha (K3) | vyžaduje K2; mění četnost přeučování; každá úloha platí import torch + start CUDA a čekání ve frontě `qgpu` |
| Řetězce zvlášť | každý řetězec = úloha po úsecích (K5) | varianta C |

Dělit řídicí část jemněji než na úseky nemá smysl: mezi dvěma vyhodnoceními
modelu dělá řetězec jen krátký výpočet a jinak čeká. Výhodou řídicího jobu je, že
je **malý** (1/8 uzlu), ne že je krátký; délku úseku lze volit libovolně do 48 h.

## Zdroje

- Karolina: https://docs.it4i.cz/en/docs/general/run-jobs/resource-allocation/karolina-partitions ;
  https://docs.it4i.cz/en/docs/general/run-jobs/job-sub-exec/karolina-slurm ;
  https://docs.it4i.cz/en/docs/general/run-jobs/resource-allocation/resource-accounting ;
  https://docs.it4i.cz/en/docs/clusters/karolina/compute-nodes
- HQ fronty a zdroje: https://it4innovations.github.io/hyperqueue/stable/deployment/allocation/ ;
  https://it4innovations.github.io/hyperqueue/stable/jobs/resources/

- HQ: https://github.com/It4innovations/hyperqueue (releases, CHANGELOG, issues #715, #981, PR #896);
  https://it4innovations.github.io/hyperqueue/stable/ (faq, python, jobs/openjobs,
  jobs/multinode, jobs/notify, jobs/failure, jobs/streaming, deployment)
- Beránek, disertace 2024: https://kobzol.github.io/phd/
- IT4I: https://docs.it4i.cz/en/docs/general/run-jobs/capacity-computing/hyperqueue ;
  CSC: https://docs.csc.fi/apps/hyperqueue/ ; CSCS: https://docs.cscs.ch/running/hyperqueue/
- UM-Bridge HPC: https://um-bridge-benchmarks.readthedocs.io/en/docs/umbridge/hpc.html ;
  https://github.com/UM-Bridge/umbridge/tree/main/hpc
- https://arxiv.org/abs/2503.22645 ; https://arxiv.org/abs/2606.25693 ; https://arxiv.org/abs/2402.13768
- Kód: mapa MPI komunikace pořízena čtením `surrDAMH/` (agent Opus), namátkově
  ověřena umístění `ObservationProvider`, `CommunicationWithChild`, `Spawn`, `mpi_pull`.
