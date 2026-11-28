# Health-Study

# Hälsostudie – Individuell uppgift

## Projektöversikt
Detta projekt är en individuell dataanalys av en hälsostudie. Datasetet innehåller information om 800 deltagare: ålder, kön, längd, vikt, systoliskt blodtryck, kolesterol, rökvanor och sjukdomsstatus.

Syftet är att analysera datan i Python och presentera resultaten i reproducerbara Jupyter Notebooks, med kod, grafer och förklaringar på ett och samma ställe.

### Frågeställningar
- Hur ser datan ut, och finns det saknade värden, dubbletter eller extremvärden?
- Hur fördelas ålder, vikt, blodtryck, kolesterol och rökvanor?
- Hur väl stämmer en simulering med den verkliga andelen sjuka?
- Mellan vilka värden ligger det genomsnittliga blodtrycket (95 % konfidensintervall)?
- Har rökare högre medelblodtryck än icke-rökare?
- Hur säkert är hypotestestet (power)?
- Vilka variabler hänger ihop med blodtryck och sjukdom?

## Dataset
- Fil: `Data/health_study_dataset.csv`
- Kolumner: id, age (år), sex (M/F), height (cm), weight (kg), systolic_bp (mmHg), cholesterol (mmol/L), smoker (Yes/No), disease (0/1)
- Efter rensning: 800 deltagare (inga saknade värden eller dubbelletter.)

## Projektstruktur
Health_study/
├── Data/
│   └── health_study_dataset.csv
├── src/
│   ├── __init__.py
│   ├── io_utils.py
│   ├── __init__.py
│   └── stats_utils.py
├── del1.ipynb
├── del2.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

| Fil | Innehåll |
|---|---|
| `del1.ipynb` | Del 1: datarensning, beskrivande statistik, grafer, simulering, konfidensintervall, hypotesprövning och power |
| `del2.ipynb` | Del 2: moduler och klass, linjär regression, PCA, chi-två-test, multipel och logistisk regression |
| `src/io_utils.py` | Inläsning och rensning av data |
| `src/stats_utils.py` | Statistiska funktioner (konfidensintervall, bootstrap, permutationstest, power, Cramér's V) |
| `src/health_analyzer.py` | Klassen `HealthAnalyzer` som samlar analyser och grafer som metoder |

## Inlämningar
| Del | Branch | Innehåll |
|---|---|---|
| Del 1 | `Del_1` | Grundläggande analys och statistik (`del1.ipynb`) |
| Del 2 | `del_2` | Fördjupning och pipeline (`del2.ipynb`, `src/`) |

## Del 1 – Sammanfattning av resultat
- **Datarensning:** Inga saknade värden eller dubbletter. Extremvärden enligt IQR-metoden behölls eftersom de ligger inom fysiologiskt rimliga gränser.
- **Beskrivande statistik:** Medelblodtrycket är 149,2 mmHg, ca 27 % av deltagarna röker och 5,9 % har sjukdomen.
- **Simulering:** Verklig andel sjuka är 0,059 och simulerad andel (1000 personer, seed 42) är 0,060.
- **Konfidensintervall (95 %) för medelblodtryck:** (148,29; 150,07) med normalapproximation och (148,28; 150,06) med bootstrap.
- **Hypotesprövning:** Rökare har inte signifikant högre medelblodtryck än icke-rökare (skillnad 0,47 mmHg, p ≈ 0,32 med både permutationstest och Welch t-test).
- **Power-simulering (VG):** 5,1 % falska positiva vid ingen skillnad, och testet når 80 % power vid en skillnad på ca 2,5 mmHg.

## Del 2 – Resultat
- **Struktur:** Koden är uppdelad i moduler (`io_utils`, `stats_utils`) och klassen `HealthAnalyzer` med docstrings.
- **Enkel linjär regression (matriser, `lstsq`):** Blodtrycket ökar med ca 0,54 mmHg per levnadsår, R² = 0,37.
- **PCA:** PC1 förklarar 40,9 % (ålder, blodtryck, kolesterol) och PC2 26,0 % (längd, vikt).
- **Chi-två-test:** Kön och sjukdom p = 0,12 (inget samband). Rökning och sjukdom p = 0,042 (svagt samband, Cramér's V = 0,07).
- **Multipel regression (VG):** R² = 0,41 på testdata (korsvaliderat 0,39) och RMSE = 9,8 mmHg. Ålder är den viktigaste variabeln.
- **Power-analys (VG):** 80 % power vid ca 2,7 mmHg skillnad.
- **Normalitet (VG):** Shapiro-Wilk p = 0,41 (rökare) och p = 0,07 (icke-rökare), Q-Q-diagrammen ligger nära linjen.
- **Logistisk regression (VG):** Accuracy 0,944 är lika med baslinjen och ROC AUC är 0,54. Modellen har ingen praktisk prediktiv förmåga eftersom sjukdom är ovanlig (5,9 %).

## Så kör du projektet

### 1. Klona repot
```bash
git clone https://github.com/Marwa-Elsentawy/Health-Study.git 
cd Health-Study
```

### 2. Skapa en virtuell miljö
```bash
python -m venv .venv
```

### 3. Aktivera den virtuella miljön

**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```

**Windows (Git Bash):**
```bash
source .venv/Scripts/activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 4. Installera beroenden
```bash
python -m pip install -r requirements.txt
```

### 5. Kör notebooken
Öppna projektet i VS Code, välj Python-tolken `.venv` som Jupyter-kernel och kör **Restart & Run All** i `del1.ipynb` (och `del2.ipynb`) och `del2.ipynb`. Del 2 ligger på branchen `Del_2`.

## Verktyg och teknik
- **Python 3.13** – programmeringsspråk för all analys
- **Pandas** och **NumPy** – datahantering, statistik och simuleringar
- **Matplotlib** och **Seaborn** – grafer
- **SciPy** – statistiska tester (t-test, Shapiro-Wilk, normalfördelning)
- **scikit-learn** – regression och PCA (Del 2)
- **Jupyter Notebook** – presentation av analysen
- **Git & GitHub** – versionshantering med separata branches för varje del

## Reflektioner
- **Datarensning först:** Att kontrollera saknade värden, dubbletter och kategorier innan analysen gör att resultaten blir tillförlitliga.
- **Flera metoder ger säkrare slutsatser:** Normalapproximation och bootstrap gav nästan identiska konfidensintervall, och permutationstest och Welch t-test gav samma slutsats.
- **Moduler och klasser:** Genom att flytta koden till `src/` blev notebooken kort och läsbar, och funktionerna kan återanvändas och testas var för sig.
- **Signifikans och power hänger ihop:** Att ingen skillnad hittades betyder inte att ingen finns, men power-analysen visar att en skillnad på 3 mmHg eller mer sannolikt hade upptäckts.
- **Accuracy kan vilseleda:** Den logistiska modellen hade hög accuracy (0,944) men ingen prediktiv förmåga, eftersom en baslinje som alltid gissar ”frisk” ger samma resultat. ROC AUC och förväxlingsmatrisen avslöjar detta.
- **Samband är inte orsak:** Alla resultat bygger på observationsdata.
