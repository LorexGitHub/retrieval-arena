# Evaluationsdesign: messen, vergleichen, Schlüsse ziehen

Stand 2026-10-03. Kein Ticket; im Chat angefragt. Dieses Dokument fasst die Notizen in [`research/`](research/) zu einem durchgehenden Ablauf zusammen: vom einzelnen Trial bis zur Antwort auf die Forschungsfragen. Jede Methode nennt ihr Quellpaper; die Details und weiteren Belege stehen in der jeweils verlinkten Notiz. „(berechnet)“ markiert eigene Rechnungen, „(Vorschlag)“ eigene Empfehlungen ohne Quelle. Begriffe folgen [CONTEXT.md](../CONTEXT.md).

## 0. Welche Fragen beantwortet werden

Es gibt zwei Fassungen der Fragestellung:

| Fassung | Frage |
|---|---|
| **Exposé** (PDF im Thesis-Ordner) | Kernfrage: „Wie beeinflusst die Wahl des Embedding-Modells in der Retrieval-Phase die generierte Ausgabe in einer RAG-Pipeline?“ Dazu: „welche dieser Metriken die höchste Korrelation mit der finalen Generierungsqualität aufweist“. |
| **Aktuelle Fassung** (Map [#1](https://github.com/LorexGitHub/retrieval-arena/issues/1), Titel „Prädiktive Validität von Retrieval-Metriken in RAG-Pipelines“) | **Hauptfrage (HF):** Inwieweit sagen etablierte Retrieval-Metriken (Hit Rate@k, MRR@k, NDCG@k) die Antwortqualität der nachgelagerten Generierung vorher? **Teilfrage 1 (TF1):** Welchen Anteil der erreichbaren Antwortqualität (Headroom) bestimmt die Wahl des Embedding-Modells? **Teilfrage 2 (TF2):** Ab welcher Retrieval-Qualität bringen Verbesserungen keine messbar besseren Antworten mehr? |

Die aktuelle Fassung zerlegt die Kernfrage des Exposés in drei messbare Teile. Abschnitt 5.4 zeigt, wie sich die Kernfrage aus den drei Antworten zusammensetzt. Das Exposé-PDF sollte auf die aktuelle Fassung aktualisiert werden (Vorschlag).

## 1. Versuchsaufbau auf einen Blick

```
                 ┌─ Embedding-Modell 1 … 10 ─┐
Anfrage ─────────┼─ BM25 ─────────────────────┼─► Top-k-Chunks ─┐
                 ├─ Oracle (nur Gold-Chunk) ──┤                 ├─► Generator ─► Antwort
                 └─ No-Context (kein Kontext) ┘                 │
                                                                │
   Retrieval-Metriken: Top-k vs. Gold-Chunk (kein LLM) ◄────────┘
   Generierungsmetriken: Antwort vs. Referenzantwort (Judge-LLM + deterministische Metriken)
```

- **Bedingungen.** Zehn Embedding-Modelle sind die einzige unabhängige Variable. BM25 ist ein lexikalischer Vergleichswert, kein Kandidat. Oracle (obere Schranke) und No-Context (untere Schranke) sind Kontrollbedingungen, die die Skala der Antwortqualität festlegen ([CONTEXT.md](../CONTEXT.md)).
- **Konstant gehalten:** Korpus und Chunking, k, Prompt-Template, Generator und Decoding (Temperatur 0, fester Seed, Anfragen seriell). Einzelheiten und Belege in Abschnitt 4.1.
- **Datensätze.** Ein primärer Datensatz und eine Replikation. Die Pilotstudie hat RepLiQA (fiktive Inhalte, große Headroom, keine Kontamination) und MIRAGE (Wikipedia, Embedding-Modelle schlagen BM25) bestätigt ([pilot.md](research/pilot.md), [qa-datasets.md](research/qa-datasets.md)). Die Wahl ist Ticket [#11](https://github.com/LorexGitHub/retrieval-arena/issues/11).
- **Analyseeinheit ist der Trial:** eine Anfrage unter einer Bedingung, mit abgerufenen Chunks, generierter Antwort und allen Scores. Jede Anfrage läuft unter jeder Bedingung. Trials sind also nach Anfragen gruppiert („genestet“), und **die Anfrage ist die Einheit, über die resampelt wird** ([statistics.md](research/statistics.md) §0).
- **Ausgabe des Harness:** eine Tabelle im Long-Format, eine Zeile pro Trial: `query_id`, `condition`, jede Retrieval- und Generierungsmetrik, Rang des ersten Gold-Chunks, Anzahl Gold-Chunks, gefundene Gold-Chunks im Top-k, plus vollständiges Top-k mit Scores. Die gesamte Statistik läuft danach in einem Python-Notebook ([statistics.md](research/statistics.md) §7).

## 2. Messung pro Trial

### 2.1 Retrieval-Metriken (Prädiktoren)

Sie werden ohne LLM berechnet: Liegt ein Gold-Chunk im Top-k, und auf welchem Rang?

| Metrik | Definition | Rolle |
|---|---|---|
| **Hit Rate@k** | 1, wenn mindestens ein Gold-Chunk unter den ersten k ist, sonst 0 | Primäre Retrieval-Metrik: Hat der Generator den Gold-Chunk überhaupt gesehen? |
| **MRR@k** | 1 / Rang des ersten Gold-Chunks, 0 jenseits von k | Prädiktor; nur relevant, wenn die Position im Kontext zählt |
| **NDCG@k** | Σ rel_i / log₂(i+1), normiert auf den idealen DCG ([Järvelin & Kekäläinen, ACM TOIS 2002][jarvelin]) | Prädiktor |
| Precision@k | Anteil der Gold-Chunks im Top-k | Sekundär: misst indirekt den Anteil ablenkender Chunks |

- **Cutoff = k des Generators.** Ein Gold-Chunk unterhalb von k erreicht den Generator nie. BERGEN wählt Recall@5, „as this reflects the number of passages used as context to the LLM“ ([Rau et al., Findings of EMNLP 2024][bergen]). Das nDCG@10 aus MTEB ist daher nur dann die RAG-Metrik, wenn k = 10 ([comparing-embedding-models.md](research/comparing-embedding-models.md) §3).
- **Bei genau einem Gold-Chunk sind MRR@k und NDCG@k rangidentisch.** Beide sind streng fallende Funktionen desselben Rangs r, und Hit Rate@k vergröbert r. Rangkorrelationen mit der Antwortqualität sind dann identisch. Echte Unterschiede in der prädiktiven Validität entstehen nur bei Anfragen mit mehreren Gold-Chunks ([statistics.md](research/statistics.md) §1). Im RepLiQA-Pilot waren es im Schnitt 1,7 Gold-Chunks pro Anfrage ([pilot.md](research/pilot.md)); dort ist die Frage „welche Metrik ist die beste?“ also beantwortbar.
- **Gleichstände** im Score werden nach Score, dann nach Chunk-ID aufgelöst. So machen es trec_eval und MTEB ([Lin & Yang, SIGIR 2019][lin-yang]).

### 2.2 Generierungsmetriken (Zielgrößen)

Das Exposé listet sechs Generierungsmetriken. Die Recherche ordnet ihnen unterschiedliche Rollen zu:

| Exposé-Metrik | Rolle | Begründung |
|---|---|---|
| **Korrektheit gegenüber der Referenzantwort (Judge-LLM)** | **Primäre Zielgröße** | Für alle Bedingungen definiert, auch für No-Context. Judges korrelieren mit Menschen deutlich besser als lexikalische Metriken: Spearman ρ 67,5 (GPT-4-Judge) gegenüber 27,3 (Exact Match) und 47,3 (F1) auf 1.200 Antworten ([Adlakha et al., TACL 2024][adlakha]). Ersetzt den ganzheitlichen „LLM Quality Score 1–5“ durch ein referenzbasiertes Urteil auf binärer oder 3-stufiger Skala ([judging.md](research/judging.md)). |
| Token Recall, Containment | Deterministische Begleitmetriken für jeden Trial, ohne Judge-Kosten | Token Recall erreicht ρ 60,0 mit menschlichen Urteilen ([Adlakha et al.][adlakha]). Containment ordnet Systeme auf kurzen Antworten fast wie GPT-4 Turbo (Rangkorrelation 0,99) ([Thakur et al., „Judging the Judges“][thakur]). Auf RepLiQAs Satz-Antworten versagt Containment (Oracle 0,22) ([pilot.md](research/pilot.md)). |
| Exact Match, ROUGE-L F1 | Nur zur Kontinuität mit dem Exposé berichten | Ausführliche Antworten machen EM und F1 unzuverlässig ([Adlakha et al.][adlakha]). |
| Semantic Similarity | Sekundär | Braucht selbst ein Embedding-Modell. Das darf kein Modell aus dem Roster sein, sonst misst die Zielgröße mit dem Prädiktor ([judging.md](research/judging.md)). |
| Faithfulness | Sekundär, nur für Bedingungen mit Kontext | Für No-Context undefiniert: Es gibt keinen Kontext, dem die Antwort treu sein könnte. RAGAS liefert dann NaN, autoevals 0 ([judging.md](research/judging.md)). Als „undefiniert“ speichern, nicht als 0. |
| Answer Relevancy | Sekundär | Validierung in RAGAS nur paarweise und schwach (Übereinstimmung 0,78) ([Es et al., EACL 2024][ragas]; [judging.md](research/judging.md)). |

**Enthaltungen** („Ich weiß es nicht“) brauchen eine feste Regel, weil Metriken sie widersprüchlich werten. Die RAGAS-Antwortkorrektheit gibt einer Antwort ohne extrahierbare Aussagen eine Faktizität von 1,0 ([judging.md](research/judging.md)). Vorschlag: Enthaltung = falsch für die Korrektheit; die Enthaltungsrate je Bedingung separat berichten.

## 3. Das Judge-LLM

### 3.1 Was es tut

Das Judge-LLM bekommt pro Trial die Frage, die generierte Antwort und die Referenzantwort. Es gibt ein Urteil zurück, z. B. `{"correct": true}`. Es wird nicht trainiert, sondern nur per Prompt eingesetzt; eine Loss-Funktion gibt es deshalb nicht. Die Rolle des Fehlermaßes übernimmt die Übereinstimmung mit menschlichen Annotationen (3.2).

**Konfiguration** (Belege in [judging.md](research/judging.md)):

- Eine andere Modellfamilie als der Generator. GPT-4 bevorzugte eigene Antworten um 10 %, Claude-v1 um 25 % ([Zheng et al., NeurIPS 2023 D&B][zheng]). Selbstpräferenz wächst mit der Fähigkeit, eigenen Text zu erkennen ([Panickssery et al. 2024][panickssery]).
- Referenzgeführt bewerten. Das senkte GPT-4s Fehlurteile bei Mathe-Aufgaben von 14/20 auf 3/20 ([Zheng et al.][zheng]).
- Kurzer Prompt, binäre oder 3-stufige Skala, Temperatur 0, strukturierte JSON-Ausgabe. Kleine Judges verlieren mit längeren Anweisungen an Übereinstimmung ([Thakur et al.][thakur]).
- Ein Judge-Aufruf pro Trial für die primäre Zielgröße. Mehrstufige RAGAS-Metriken kosten 2–4 Aufrufe ([judging.md](research/judging.md) §2).

### 3.2 Validierung gegen menschliche Annotationen

1. **Stichprobe:** mindestens 100 Trials, geschichtet über alle Bedingungen einschließlich Oracle und No-Context. Bei 50 Trials ist die Übereinstimmung nur auf etwa ±0,20 genau, bei 100 auf etwa ±0,14 (berechnet in [judging.md](research/judging.md) §4). ARES empfiehlt „at least 50 examples but several hundred examples is ideal“ ([Saad-Falcon et al., NAACL 2024][ares]).
2. **Blind annotieren:** Der Annotator sieht weder Bedingung noch Judge-Urteil (Vorschlag).
3. **Übereinstimmung:** Krippendorffs α, für die binären Labels auf nominalem Niveau (entschieden 2026-10-31, [analysis-plan.md](analysis-plan.md), letzter Abschnitt). Cohens κ ([Cohen 1960][cohen-1960]) entfällt: Krippendorff lehnt κ als Reliabilitätsmaß ab und gibt seine Schwellen nur für α an. Prozentuale Übereinstimmung allein reicht nicht: „high percent agreement can still give scores that differ 10-20 points from human-assigned scores“ ([Thakur et al.][thakur]).
4. **Schwelle (vorregistriert):** α ≥ 0,667 als Untergrenze, 0,80 als Ziel ([Krippendorff 2004][krippendorff], „Recommendations“ (iii) und Endnote 14, am Autorenmanuskript geprüft 2026-10-31; ursprünglich aus seinem Buch *Content Analysis*, 2. Aufl., S. 241; Map #1). Zum Vergleich: Judges mit 7–14B Parametern erreichen auf binärer, referenzgeführter Kurzantwort-QA Scott's π von 0,67–0,78, Menschen untereinander 0,96 ([Thakur et al.][thakur]).
5. **Test-Retest und Bias-Proben:** denselben Satz zweimal bewerten lassen; zusätzlich aufgeblähte Antworten, Dummy-Antworten und vertauschte Referenzreihenfolge testen. LLM-Judges zeigen „low intra-rater reliability … across different runs“ ([Haldar & Hockenmaier, EMNLP 2025][haldar]).
6. **Prompt-Entwicklung trennen:** Wird der Judge-Prompt iterativ verbessert, geschieht das auf einem eigenen Entwicklungssatz (z. B. 30 Trials). Das berichtete α stammt aus dem unberührten Validierungssatz (Vorschlag).

**Folge für die Hauptfrage.** Messfehler im Judge schwächt jede beobachtete Korrelation ab, ungefähr um den Faktor √(Reliabilität) ([Spearman 1904][spearman]). Beispiel (berechnet): Bei einer wahren Korrelation von 0,30 und einer Judge-Reliabilität von 0,70 beobachtet man nur etwa 0,25. Die Reliabilität aus dem Test-Retest fließt deshalb in eine Sensitivitätsanalyse mit minderungskorrigierten Werten (Abschnitt 5.1).

## 4. Embedding-Modelle vergleichen

Der vollständige Entscheidungsablauf steht in [comparing-embedding-models.md](research/comparing-embedding-models.md); hier die Kurzfassung.

### 4.1 Fairer Vergleich: alles außer dem Embedding-Modell fixieren

| Faktor | Festlegung | Quelle |
|---|---|---|
| Chunking | Ein Chunking pro Datensatz, unabhängig vom Embedding-Modell | BES4RAG koppelt die Chunk-Länge an die maximale Eingabelänge jedes Modells; das vermischt Chunking- und Modelleffekt ([Canale et al., CLiC-it 2025][bes4rag]) |
| Suche | Exakt (Brute Force), keine approximative Suche | So rechnet MTEB ([MTEB-Quellcode][mteb-search]). Approximative Suche (IVF/HNSW) vergleicht „only a fraction of the database“ ([FAISS-Wiki][faiss]) |
| Prompts, Pooling, Normalisierung, Ähnlichkeitsfunktion, Maximallänge | Jeweils die des Modells selbst; jedes Modell gegen Python-Referenzvektoren prüfen | [embedding-runtime.md](research/embedding-runtime.md) |
| Generator-Decoding | Temperatur 0, fester Seed, seriell | Selbst „deterministische“ Einstellungen streuen um bis zu 15 % Genauigkeit ([Atil et al. 2024/25][atil]). Im Pilot waren 79 von 80 Wiederholungen identisch ([pilot.md](research/pilot.md)) |

### 4.2 Was „besser“ heißt und wie entschieden wird

1. **Kriterium:** bessere Antwortqualität (Judge-Korrektheit) mit demselben Generator auf denselben Anfragen. Retrieval-Metriken sind Diagnose, nicht Kriterium. Die Arbeit prüft gerade, ob sie Antwortqualität vorhersagen; sie können deshalb nicht zugleich „besser“ definieren (Vorschlag).
2. **Gepaarter Test pro Anfrage:** Für jedes Modellpaar die Differenz der Antwortqualität pro Anfrage bilden. p-Wert aus gepaartem t-Test oder Randomisierungstest, Konfidenzintervall aus dem Anfrage-Bootstrap. Zwischen Randomisierungs-, Bootstrap- und t-Test gibt es „little practical difference“ ([Smucker, Allan & Carterette, CIKM 2007][smucker]). Der Bootstrap-Shift-Test zeigt aber „a systematic bias towards small p-values“; daher Bootstrap nur für Intervalle, nicht für p-Werte ([Urbano, Lima & Hanjalic, SIGIR 2019][urbano]). Das ist eine Änderung gegenüber dem „pairwise bootstrap“ des Exposés ([statistics.md](research/statistics.md) §4).
3. **Mehrfachvergleiche:** Zehn Embedding-Modelle ergeben 45 Paare pro Metrik und Datensatz. Korrektur nach Holm ([Holm 1979][holm]); ohne Korrektur werden p-Werte in IR-Experimenten unterschätzt ([Carterette, ACM TOIS 2012][carterette]). In statsmodels `method="holm"` explizit setzen; der Standard ist Holm–Šidák.
4. **Kleinster relevanter Unterschied (SESOI) vorab festlegen,** z. B. 0,05 auf einer 0–1-Skala ([Lakens, Scheel & Isager, AMPPS 2018][lakens-2018]). Daraus folgen vier mögliche Urteile:

   | Urteil | Bedingung |
   |---|---|
   | A **besser** als B | Holm-p < 0,05 und 95-%-KI der Differenz liegt über 0 |
   | A und B **äquivalent** | 90-%-KI liegt ganz in ±SESOI (TOST; [Lakens 2017][lakens-2017]) |
   | B **nicht unterlegen** | Obere Grenze des 95-%-KI von A − B liegt unter +SESOI |
   | **unentschieden** | sonst |

5. **Pro Datensatz entscheiden.** Rohwerte nicht über Datensätze mitteln ([Demšar, JMLR 2006][demsar]). Ein Modell gilt nur dann insgesamt als besser, wenn die Replikation dasselbe Vorzeichen zeigt (Vorschlag). Das ist nötig, weil das beste Embedding-Modell je Datensatz wechselt ([BES4RAG][bes4rag]) und BM25 auf RepLiQA über, auf MIRAGE unter allen Embedding-Modellen liegt ([pilot.md](research/pilot.md)).
6. **Bei Äquivalenz entscheiden die Kosten:** weniger Parameter, kleinere Dimension, schnelleres Einbetten. Diese Felder führt MTEB ([Chung et al. 2025][mteb-maint]).

### 4.3 Wie viele Anfragen nötig sind (berechnet)

Kleinster nachweisbarer Unterschied δ = (z₁₋α/₂ + z₁₋β) · σ_d / √n, mit Power 0,8. σ_d ist die Standardabweichung der gepaarten Differenzen aus dem Pilot (Token Recall). Formel nach [Sakai, IRJ 2016][sakai-2016]; nachgerechnet in [comparing-embedding-models.md](research/comparing-embedding-models.md) §4.

| σ_d | n = 500, ein Vergleich | n = 500, 45 Paare | n = 1.000, 45 Paare |
|---|---|---|---|
| 0,40 (RepLiQA) | 0,050 | 0,073 | 0,052 |
| 0,47 (MIRAGE) | 0,059 | 0,086 | 0,061 |

Für δ = 0,05 braucht es also etwa 505–696 Anfragen bei einem Vergleich und etwa 1.083–1.493 Anfragen bei 45 korrigierten Paaren. Die σ_d-Werte stammen aus 50 Anfragen mit einem Platzhalter-Generator. Vor dem Hauptlauf sollte σ_d auf etwa 100 Anfragen mit dem echten Judge neu geschätzt werden (Vorschlag).

### 4.4 Paarweise „Arena“-Urteile nicht als Hauptmaß

Ein Judge, der zwei Antworten direkt vergleicht, ist anfälliger: Paarweise Präferenzen kippen unter Ablenkungsmerkmalen in etwa 35 % der Fälle, absolute Bewertungen in 9 % ([Tripathi et al., COLM 2025][tripathi]). Bei 45 Paaren × 500 Anfragen kostet das 22.500 Judge-Aufrufe, mit Positionstausch 45.000, statt 5.000 bei Einzelbewertung (berechnet). Vor allem liefert ein Paarurteil keinen Score pro Trial; die Hauptfrage braucht aber genau diesen. Paarweise Urteile eignen sich höchstens als Robustheitsprüfung auf einer Teilmenge (Vorschlag).

## 5. Von den Daten zu den Antworten auf die Forschungsfragen

**Grundregeln für alle Analysen** ([statistics.md](research/statistics.md) §0):

- **Die Anfrage ist die Resampling-Einheit.** Jedes Konfidenzintervall kommt aus einem Anfrage-Cluster-Bootstrap: Jede gezogene Anfrage bringt alle ihre Trials mit. Der Cluster-Bootstrap liefert konsistente Varianzschätzungen für gruppierte Daten ([Field & Welsh, JRSS B 2007][field-welsh]). Standard ist BCa ([DiCiccio & Efron, Stat Sci 1996][diciccio-efron]), mit Perzentil-Intervallen als Kontrolle.
- **Kontrollbedingungen nur in der Headroom-Analyse.** Oracle hat per Konstruktion Retrieval-Metriken = 1, No-Context hat keine. Würde man sie in Korrelationen aufnehmen, entstünden künstliche Extrempunkte, die jede Korrelation aufblähen. Korrelationen laufen deshalb nur über die 11 Retriever-Bedingungen.
- **Getrennt pro Datensatz und Generierungsmetrik.** Primär ist die Judge-Korrektheit; alles andere ist sekundär oder Sensitivitätsanalyse.
- **Die Schlüsse gelten bedingt auf das Roster.** Die Bedingungen sind fest gewählt, keine Zufallsstichprobe von Embedding-Modellen. Eine Verallgemeinerung auf „Embedding-Modelle allgemein“ bräuchte Varianz auf Bedingungsebene, die zehn Modelle nicht schätzen können. Das ist als Limitation zu nennen.

### 5.1 Hauptfrage: Sagen Retrieval-Metriken die Antwortqualität vorher?

**Schritt 1 – gepoolte Assoziation auf Trial-Ebene.** Pearson-r (für Hit Rate@k ist das die punktbiseriale Korrelation) und Kendalls τ-b, das Bindungen in beiden Variablen korrigiert. Intervalle aus dem Anfrage-Bootstrap, nie aus naiven p-Werten über alle ~5.500 Trials ([statistics.md](research/statistics.md) §1). Sind beide Größen binär (Hit vs. korrekt), ist P(korrekt | Hit) − P(korrekt | Miss) mit Bootstrap-KI am leichtesten zu lesen.

**Schritt 2 – innerhalb vs. zwischen Anfragen trennen.** Das ist der Kern der Analyse. Die gepoolte Korrelation mischt zwei Effekte:

- *zwischen Anfragen:* Schwere Anfragen drücken Retrieval und Antwort gleichzeitig nach unten;
- *innerhalb einer Anfrage:* Die Bedingung (das Embedding-Modell) verändert die Retrieval-Qualität bei gleicher Anfrage.

Unterscheiden sich die beiden, ist der gepoolte Koeffizient „an uninterpretable weighted average of the two processes“ ([Bell & Jones, PSRM 2015][bell-jones]). Für die Wahl des Embedding-Modells zählt der Effekt innerhalb der Anfrage: Bekommt dieselbe Frage eine bessere Antwort, wenn der Gold-Chunk besser platziert ist?

- **Repeated-measures-Korrelation (rmcorr)** schätzt diese gemeinsame Assoziation innerhalb der Anfragen, als ANCOVA mit der Anfrage als Faktor ([Bakdash & Marusich, Front. Psychol. 2017][rmcorr]); in Python `pingouin.rm_corr`, Intervalle per Anfrage-Bootstrap.
- **Within-between-Modell (Mundlak):** y = β₀ + β_W (x − x̄_Anfrage) + β_B x̄_Anfrage + u_Anfrage + ε. β_W ist der Effekt innerhalb, β_B der Effekt zwischen Anfragen, beide in einem Modell ([Bell & Jones 2015][bell-jones]); in Python `statsmodels` `MixedLM`.
- Berichten, wie viele Anfragen überhaupt Streuung zwischen den Bedingungen haben. Anfragen, bei denen alle Retriever gleich abschneiden, tragen nichts zum Effekt innerhalb bei. Im Pilot trennten ein Drittel bis zwei Fünftel der Anfragen die Retriever auf Hit@5 ([pilot.md](research/pilot.md)).

**Schritt 3 – erklärte Varianz pro Metrik.** Pro Retrieval-Metrik ein eigenes Modell mit nur diesem Prädiktor, und drei R²-Werte ([statistics.md](research/statistics.md) §3):

1. gepooltes R² (= r²);
2. R² innerhalb der Anfragen (= r_rm²);
3. marginales R² des Random-Intercept-Modells ([Nakagawa, Johnson & Schielzeth, J R Soc Interface 2017][nakagawa]).

Dazu den ICC der Antwortqualität: wie viel Varianz allein die Anfrage-Schwierigkeit erklärt. Die Wahl des Embedding-Modells kann höchstens den Rest (1 − ICC) erreichen. Im Pilot lag der ICC bei 0,26 (RepLiQA) und 0,02 (MIRAGE) ([pilot.md](research/pilot.md)).

**Schritt 4 – welche Metrik sagt am besten vorher** (die Frage aus dem Exposé). Für jedes Metrik-Paar das Bootstrap-KI von R²_A − R²_B, berechnet auf denselben Resamples. Die Metriken nicht gemeinsam in ein Modell stecken, sie sind stark kollinear. Bei einem einzigen Gold-Chunk sind MRR@k und NDCG@k rangidentisch (Abschnitt 2.1). Ein Unterschied kann dann nur aus Anfragen mit mehreren Gold-Chunks kommen.

**Schritt 5 – Sensitivitätsanalysen:**

- *Minderungskorrektur:* r_korrigiert ≈ r_beobachtet / √(Reliabilität des Judges) ([Spearman 1904][spearman]). Reliabilität aus dem Test-Retest des Judges (3.2).
- *Zweites Relevanzlabel:* Chunks, die die Antwort enthalten, zusätzlich als relevant werten. In eRAG verdoppeln solche Labels Kendalls τ etwa, von 0,18–0,22 auf 0,33–0,36 auf NQ ([Salemi & Zamani, SIGIR 2024][erag]; [prior-work.md](research/prior-work.md)).
- *Lexikalische Überlappung als Kovariate:* RepLiQAs Fragen wurden aus Zusammenfassungen und mit der Anweisung „Use proper nouns and specific details“ geschrieben ([Monteiro et al., NeurIPS 2024 D&B][repliqa]). Das erklärt wahrscheinlich BM25s Vorsprung ([model-validation.md](research/model-validation.md) §5). Die Korrelationen mit und ohne Adjustierung für die Überlappung (z. B. BM25-Rang des Gold-Chunks) berichten (Vorschlag).
- *Bedingungsebene, nur deskriptiv:* Spearman-Korrelation zwischen mittlerer Hit Rate@k und mittlerer Antwortqualität über die 11 Retriever-Bedingungen, dazu der Abgleich mit MTEB(eng, v2) Retrieval ([Enevoldsen et al., ICLR 2025][mmteb]). Mit n = 11 ist das keine Inferenz, sondern eine Illustration.

**Wie man zu einem Schluss kommt.** Die Interpretationsschwellen werden vorab festgelegt. Als Anker dienen Cohens Konventionen für r: 0,10 klein, 0,30 mittel, 0,50 groß ([Cohen 1988][cohen-1988]). Dazu die Vorarbeiten: gepoolt pro Anfrage Kendall τ 0,18–0,22 auf NQ und 0,02–0,11 auf HotpotQA ([eRAG][erag]); innerhalb der Anfrage Spearman etwa 0,5–0,74 ([UDCG, Trappolini et al. 2025][udcg]). Mögliche Ergebnisse und ihre Lesart (Vorschlag):

| Ergebnis | Lesart | Schluss für die Hauptfrage |
|---|---|---|
| Innerhalb hoch (KI-Untergrenze von r_rm ≥ 0,5), gepoolt niedrig | Die Metriken sagen voraus, welcher Kontext *für dieselbe Anfrage* besser ist. Die absolute Antwortqualität hängt stark an der Anfrage-Schwierigkeit. | Prädiktiv valide für den **Vergleich** von Embedding-Modellen auf denselben Anfragen, nicht als absoluter Qualitätsindikator. |
| Beide hoch | Gute Stellvertreter für die Antwortqualität | Retrieval-Metriken genügen für die Auswahl eines Embedding-Modells. |
| Beide niedrig (KI-Obergrenze < 0,3) | Die Metriken erfassen wenig von dem, was die Antwort bestimmt. Mögliche Mechanismen: Distraktoren, unvollständige Gold-Labels, Generator kennt die Antwort schon (Abschnitt 6). | Retrieval-Metriken allein reichen nicht; eine End-to-End-Evaluation ist nötig. |
| ΔR²-KI zwischen zwei Metriken ohne die 0 | Eine Metrik sagt verlässlich besser vorher | Empfehlung dieser Metrik |
| Ergebnis kippt zwischen Datensätzen | Prädiktive Validität hängt vom Datensatz ab | Nur datensatzbezogene Aussage |

### 5.2 Teilfrage 1: Welchen Headroom-Anteil bestimmt die Wahl des Embedding-Modells?

**Definitionen** ([CONTEXT.md](../CONTEXT.md); [statistics.md](research/statistics.md) §5):

- Headroom = Q̄_Oracle − Q̄_No-Context: der Teil der Antwortqualität, den Kontext überhaupt liefern kann.
- Headroom-Anteil einer Bedingung: H_c = (Q̄_c − Q̄_No-Context) / (Q̄_Oracle − Q̄_No-Context). Gebildet als Quotient von Mittelwerten über dieselben Anfragen, nicht als Mittel von Quotienten pro Anfrage: Die Headroom einer einzelnen Anfrage ist oft 0 oder negativ. H_c < 0 (Kontext schadet) und H_c > 1 sind zulässige Werte.
- KI aus einem gemeinsamen Anfrage-Bootstrap aller Bedingungen (BCa, `scipy.stats.bootstrap(paired=True)`). Zuerst das KI der Headroom selbst berichten: Liegt es nahe 0, wird der Quotient instabil ([Fieller, JRSS B 1954][fieller]).

**Die Antwort auf TF1 besteht aus drei Zahlen** (Vorschlag):

1. **Spannweite S = H_bestes − H_schlechtestes** über die Embedding-Modelle. Das ist (Q̄_bestes − Q̄_schlechtestes) / Headroom: der Teil der erreichbaren Antwortqualität, über den die Wahl entscheidet. Im Bootstrap wird in jedem Resample neu bestimmt, welches Modell das beste und welches das schlechteste ist. Sonst überschätzt die Auswahl des Maximums die Spannweite („winner's curse“; Begründung von mir).
2. **Restlücke 1 − H_bestes:** der Teil, den kein Embedding-Modell schließt (Retrieval-Fehler, Distraktoren).
3. **H von BM25** als lexikalischer Vergleichswert.

Ob der Unterschied zwischen zwei Modellen signifikant ist, braucht keinen eigenen Test. H_A − H_B = (Q̄_A − Q̄_B) / Headroom hat denselben Nenner, also dasselbe Vorzeichen und dieselbe Signifikanz wie der gepaarte Test aus 4.2 ([statistics.md](research/statistics.md) §5).

**Illustration mit den Pilotzahlen** (RepLiQA, 50 Anfragen, Token Recall, nur zur Veranschaulichung): No-Context 0,15, Oracle 0,63, Headroom 0,48. H: BM25 1,00, bge-small 0,89, MiniLM 0,76, bge-base 0,73 ([pilot.md](research/pilot.md)). Die Spannweite der drei Embedding-Modelle ist 0,89 − 0,73 = 0,16 (berechnet): Die Wahl entschied über 16 % des Erreichbaren, das beste Modell ließ 11 % offen. Mit 50 Anfragen liegt das noch im Rauschen.

**Praktische Relevanz:** Liegt S unter SESOI / Headroom (bei 0,05 / 0,48 also etwa 0,10, berechnet), ist die Wahl unter den getesteten Modellen praktisch egal, selbst wenn einzelne Paare signifikant sind (Vorschlag).

### 5.3 Teilfrage 2: Ab welcher Retrieval-Qualität werden Antworten nicht mehr besser?

**Prädiktor auf Trial-Ebene:** Rang des ersten Gold-Chunks (1 … k oder „verfehlt“). Nicht die mittlere Retrieval-Qualität pro Embedding-Modell: Mit 11 Punkten ist keine Kurve schätzbar ([statistics.md](research/statistics.md) §6).

**Vorgehen** ([statistics.md](research/statistics.md) §6):

1. Mittlere Antwortqualität je Rangstufe, adjustiert für die Anfrage (anfrage-zentrierte Zielgröße oder Random-Intercept-Modell), mit Anfrage-Bootstrap-KIs.
2. Die monotone Kurve per isotonischer Regression zeichnen (PAVA, `sklearn` `IsotonicRegression`).
3. **Sättigungsstufe** = die niedrigste Rangstufe, deren Antwortqualität per TOST äquivalent zur Stufe „Gold-Chunk auf Rang 1“ ist, innerhalb des SESOI. „Nicht signifikant“ reicht nicht; Gleichwertigkeit muss mit einem Äquivalenztest gezeigt werden ([Lakens, SPPS 2017][lakens-2017]).
4. Gibt es viele Anfragen mit mehreren Gold-Chunks und damit einen fast stetigen Prädiktor: segmentierte Regression ([Muggeo, Stat Med 2003][muggeo]) mit Bruchpunkt-KI aus dem Anfrage-Bootstrap.

**Vorbefunde:** Die Korrektheit flacht bei 5–10 Dokumenten und einer Retrieval-Recall von etwa 0,5 ab ([Leto et al. 2024][leto]). Ablenkende Chunks drücken die Oracle-Genauigkeit von Llama2-7B von 0,564 auf 0,363 ([Cuconasu et al., SIGIR 2024][cuconasu]).

**Lesart:**

- Ist schon „Gold-Chunk irgendwo im Top-k“ äquivalent zu Rang 1, zählt nur, *ob* der Gold-Chunk ankommt, nicht *wo*. MRR@k und NDCG@k bringen dann gegenüber Hit Rate@k nichts. Das verbindet TF2 mit Schritt 4 der Hauptfrage.
- Die gegenteilige Erwartung wäre ein Positionseffekt („Lost in the Middle“, [Liu et al., TACL 2024][lost-middle]); UDCG findet ihn bei RAG nur schwach ([Trappolini et al. 2025][udcg]).
- Die Lücke zwischen „verfehlt“ und „Rang k“ zeigt, was der Gold-Chunk überhaupt wert ist.

### 5.4 Zurück zur Kernfrage des Exposés

„Wie beeinflusst die Wahl des Embedding-Modells … die generierte Ausgabe?“ Die Antwort setzt sich aus drei Teilen zusammen:

| Teil der Kernfrage | Beantwortet durch | Form der Aussage (Vorlage) |
|---|---|---|
| **Wie stark?** | Gepaarte Vergleiche (4.2) und Spannweite S (5.2) | „Die Wahl verschiebt die Antwortqualität um bis zu X Punkte (95-%-KI […]); das sind S % der Headroom. Modelle A und B sind äquivalent, C ist schlechter.“ |
| **Über welchen Weg?** | Effekt innerhalb der Anfragen (5.1, Schritt 2–3) | „Innerhalb derselben Anfrage erklärt Hit Rate@k R² % der Varianz der Antwortqualität.“ Hoch: Die Wahl wirkt über das Auffinden des Gold-Chunks. Niedrig: Sie wirkt über anderes, etwa Distraktoren oder den Inhalt der übrigen Chunks. |
| **Bis wohin?** | Sättigung (5.3) | „Ab Rang r* bzw. Retrieval-Qualität q* bringt ein besseres Embedding-Modell keine messbar besseren Antworten mehr.“ |
| **Welche Metrik?** (Exposé-Zusatz) | ΔR²-Vergleich (5.1, Schritt 4) | „Metrik M sagt die Antwortqualität am besten vorher (ΔR² […]); MRR@k und NDCG@k unterscheiden sich nur auf Anfragen mit mehreren Gold-Chunks.“ |

Jede dieser Aussagen gilt pro Datensatz und wird nur verallgemeinert, wenn die Replikation dasselbe Vorzeichen zeigt.

## 6. Validitätsbedrohungen und Gegenmaßnahmen

| Bedrohung | Wirkung | Gegenmaßnahme | Quelle |
|---|---|---|---|
| Messfehler im Judge | Schwächt alle Korrelationen ab | Validierung (Krippendorffs α), Test-Retest, Minderungskorrektur | [Thakur et al.][thakur]; [Spearman 1904][spearman] |
| Selbstpräferenz des Judges | Bevorzugt Antworten der eigenen Modellfamilie | Judge aus anderer Familie als der Generator | [Zheng et al.][zheng]; [Panickssery et al.][panickssery] |
| Unvollständige Gold-Labels | Ein anderer Chunk enthält die Antwort, zählt aber als Fehltreffer; Korrelation sinkt | Zweites Label (Antworthaltigkeit); Judged@k auf MIRAGE | [Arabzadeh et al.][arabzadeh]; [eRAG][erag]; [Thakur et al., BEIR][beir] |
| Lexikalische Verzerrung (RepLiQA) | Bevorzugt BM25 | Überlappung als Kovariate; Replikation auf MIRAGE | [Monteiro et al.][repliqa]; [Karpukhin et al., EMNLP 2020][dpr] |
| Kontamination | Embedding-Modelle kennen Wikipedia, NQ, TriviaQA aus dem Training | RepLiQA primär; MIRAGEs PopQA-Teil getrennt berichten | [qa-datasets.md](research/qa-datasets.md) |
| Generator kennt die Antworten | Headroom kollabiert | No-Context-Anker; RepLiQA-Split nach dem Trainingsschluss des Generators | [Monteiro et al.][repliqa]; [qa-datasets.md](research/qa-datasets.md) |
| Generatorgesteuerte Auswahl (MIRAGE) | Anfragen wurden mit Llama-3.1-8B gefiltert; No-Context ≈ 0 teils per Konstruktion | Offen benennen; RepLiQA als Gegenprobe | [Park et al., MIRAGE][mirage] |
| Distraktoren | Bessere Retriever bringen auch härtere Ablenker | Precision@k als Kovariate; Interpretation in 5.1 | [Cuconasu et al.][cuconasu]; [Jin et al., ICLR 2025][jin] |
| Fehlerhafte Einbettung | Ein Modell wird falsch eingebettet (Prompt, Pooling) | Fidelity-Check gegen Python-Referenzvektoren | [embedding-runtime.md](research/embedding-runtime.md) |
| Nichtdeterminismus | Wiederholungen liefern andere Antworten | Temperatur 0, fester Seed, Wiederholungsstichprobe | [Atil et al.][atil] |
| Mehrfachtests | Falsch-positive Unterschiede | Holm, vorregistrierte Testfamilien | [Carterette 2012][carterette] |
| Zu wenige Anfragen | Unterschiede unentdeckt | Power-Rechnung (4.3) | [Sakai 2016][sakai-2016] |
| Verallgemeinerung über das Roster hinaus | Schlüsse gelten nur für die getesteten Modelle | Als Limitation benennen | [statistics.md](research/statistics.md) §0 |
| Synthetische Testdaten | Leichter, lexikalisch näher, Item-Übereinstimmung nur κ 0,24–0,50 | Nicht als primärer Datensatz | [Rahmani et al., SIGIR 2024][rahmani]; [model-validation.md](research/model-validation.md) |

## 7. Was die Arbeit am Ende zeigt

Pro Datensatz (Vorschlag):

1. **Retrieval-Tabelle:** Hit Rate@k, MRR@k, NDCG@k pro Bedingung mit Bootstrap-KIs.
2. **Antwortqualität pro Bedingung** zwischen den Linien von No-Context und Oracle, mit KIs.
3. **Headroom-Anteile** als Forest-Plot, mit Spannweite S und Restlücke.
4. **Vergleichsmatrix** der 45 Paare mit den Urteilen besser / äquivalent / nicht unterlegen / unentschieden.
5. **Korrelationstabelle** pro Retrieval-Metrik: gepooltes r und τ-b, r_rm, die drei R²-Werte, ICC, ΔR²-Vergleiche, minderungskorrigierte Werte.
6. **Sättigungskurve:** Antwortqualität je Rang des ersten Gold-Chunks, isotonisch, mit TOST-Ergebnis.
7. **Judge-Validierung:** Krippendorffs α mit KI, Test-Retest, Bias-Proben, Konfusionsmatrix gegen menschliche Labels.
8. **Kosten:** Parameter, Dimension, Einbettungszeit pro Embedding-Modell.

## 8. Reihenfolge der Arbeitsschritte

1. **Analyseplan vorregistrieren**, also vor den Daten festlegen, was getan wird und was erwartet wird ([van Miltenburg et al., NAACL 2021][vanmiltenburg]). Inhalt: primärer Datensatz, Zielgröße, Retrieval-Metrik und Cutoff, Testfamilien, SESOI, Interpretationsschwellen aus 5.1.
2. **Vorlauf mit etwa 100 Anfragen**, echtem Generator und Judge: σ_d, ICC, Parse-Fehlerrate des Judges neu schätzen; daraus die Zahl der Anfragen festlegen.
3. **Judge-Validierungssatz annotieren**, getrennt in Entwicklungs- und Validierungssatz.
4. **Hauptlauf;** die Trial-Tabelle einfrieren, mit einem Manifest aus Modellversionen, Prompts, Seeds und Konfiguration.
5. **Analyse im Notebook** nach Plan; Abweichungen vom Plan als solche kennzeichnen.
6. **Bericht** mit den Tabellen und Abbildungen aus Abschnitt 7.

## Offene Entscheidungen

- **k** (ein fester Wert für alle Bedingungen; der Cutoff aller Retrieval-Metriken folgt daraus).
- **Primärer Datensatz** ([#11](https://github.com/LorexGitHub/retrieval-arena/issues/11)): RepLiQA oder MIRAGE.
- **Generator und Judge** ([#14](https://github.com/LorexGitHub/retrieval-arena/issues/14)). Der Judge ist der Engpass: etwa 62 h für 20.000 Aufrufe mit einem gleich großen lokalen Judge ([pilot.md](research/pilot.md)).
- **SESOI-Wert** und Interpretationsschwellen für 5.1.
- **Zahl der Anfragen** gegen das Budget: etwa 500 reichen für einen Unterschied von 0,05 nur ohne Korrektur (4.3).

## Quellen

Methodische Details und weitere Belege stehen in den verlinkten Notizen unter [`research/`](research/).

- [adlakha] Adlakha et al., „Evaluating Correctness and Faithfulness of Instruction-Following Models for Question Answering“, TACL 2024.
- [ares] Saad-Falcon et al., „ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems“, NAACL 2024.
- [arabzadeh] Arabzadeh et al., „Shallow pooling for sparse labels“, arXiv 2109.00062.
- [atil] Atil et al., „Non-Determinism of 'Deterministic' LLM Settings“, arXiv 2408.04667.
- [beir] Thakur et al., „BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models“, NeurIPS 2021 D&B.
- [bell-jones] Bell & Jones, „Explaining Fixed Effects: Random Effects Modeling of Time-Series Cross-Sectional and Panel Data“, PSRM 3(1), 2015.
- [bergen] Rau et al., „BERGEN: A Benchmarking Library for Retrieval-Augmented Generation“, Findings of EMNLP 2024.
- [bes4rag] Canale et al., „BES4RAG: A Framework for Embedding Model Selection in Retrieval-Augmented Generation“, CLiC-it 2025.
- [carterette] Carterette, „Multiple testing in statistical analysis of systems-based information retrieval experiments“, ACM TOIS 30(1), 2012.
- [cohen-1960] Cohen, „A Coefficient of Agreement for Nominal Scales“, Educational and Psychological Measurement 20(1), 1960.
- [cohen-1988] Cohen, *Statistical Power Analysis for the Behavioral Sciences*, 2. Aufl., 1988.
- [cuconasu] Cuconasu et al., „The Power of Noise: Redefining Retrieval for RAG Systems“, SIGIR 2024.
- [demsar] Demšar, „Statistical Comparisons of Classifiers over Multiple Data Sets“, JMLR 7, 2006.
- [diciccio-efron] DiCiccio & Efron, „Bootstrap Confidence Intervals“, Statistical Science 11(3), 1996.
- [dpr] Karpukhin et al., „Dense Passage Retrieval for Open-Domain Question Answering“, EMNLP 2020.
- [erag] Salemi & Zamani, „Evaluating Retrieval Quality in Retrieval-Augmented Generation“, SIGIR 2024.
- [faiss] FAISS-Wiki, „Faiss indexes“.
- [fieller] Fieller, „Some Problems in Interval Estimation“, JRSS B 16(2), 1954.
- [field-welsh] Field & Welsh, „Bootstrapping clustered data“, JRSS B 69(3), 2007.
- [haldar] Haldar & Hockenmaier, EMNLP 2025, arXiv 2510.27106.
- [holm] Holm, „A Simple Sequentially Rejective Multiple Test Procedure“, Scand. J. Statist. 6, 1979.
- [jarvelin] Järvelin & Kekäläinen, „Cumulated gain-based evaluation of IR techniques“, ACM TOIS 20(4), 2002.
- [jin] Jin et al., „Long-Context LLMs Meet RAG: Overcoming Challenges for Long Inputs in RAG“, ICLR 2025.
- [krippendorff] Krippendorff, „Reliability in Content Analysis“, Human Communication Research 30(3), 2004.
- [lakens-2017] Lakens, „Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses“, SPPS 8(4), 2017.
- [lakens-2018] Lakens, Scheel & Isager, „Equivalence Testing for Psychological Research: A Tutorial“, AMPPS 1(2), 2018.
- [leto] Leto et al., „Toward Optimal Search and Retrieval for RAG“, arXiv 2411.07396, 2024.
- [lin-yang] Lin & Yang, „The Impact of Score Ties on Repeatability in Document Ranking“, SIGIR 2019.
- [lost-middle] Liu et al., „Lost in the Middle: How Language Models Use Long Contexts“, TACL 12, 2024.
- [mirage] Park et al., „MIRAGE: A Metric-Intensive Benchmark for Retrieval-Augmented Generation Evaluation“, Findings of NAACL 2025.
- [mmteb] Enevoldsen et al., „MMTEB: Massive Multilingual Text Embedding Benchmark“, ICLR 2025.
- [mteb-maint] Chung et al., „Maintaining MTEB: Towards Long Term Usability and Reproducibility of Embedding Benchmarks“, arXiv 2506.21182, 2025.
- [mteb-search] MTEB-Quellcode, Tag 2.19.3, `mteb/models/search_wrappers.py`.
- [muggeo] Muggeo, „Estimating regression models with unknown break-points“, Statistics in Medicine 22, 2003.
- [nakagawa] Nakagawa, Johnson & Schielzeth, „The coefficient of determination R² and intra-class correlation coefficient from generalized linear mixed-effects models revisited and expanded“, J R Soc Interface 14, 2017.
- [panickssery] Panickssery et al., „LLM Evaluators Recognize and Favor Their Own Generations“, arXiv 2404.13076, 2024.
- [ragas] Es et al., „RAGAS: Automated Evaluation of Retrieval Augmented Generation“, EACL 2024 (Demo).
- [rahmani] Rahmani et al., „Synthetic Test Collections for Retrieval Evaluation“, SIGIR 2024.
- [repliqa] Monteiro et al., „RepLiQA: A Question-Answering Dataset for Benchmarking LLMs on Unseen Reference Content“, NeurIPS 2024 D&B.
- [rmcorr] Bakdash & Marusich, „Repeated Measures Correlation“, Frontiers in Psychology 8:456, 2017.
- [sakai-2016] Sakai, „Topic set size design“, Information Retrieval Journal 19(3), 2016.
- [smucker] Smucker, Allan & Carterette, „A Comparison of Statistical Significance Tests for Information Retrieval Evaluation“, CIKM 2007.
- [spearman] Spearman, „The Proof and Measurement of Association between Two Things“, American Journal of Psychology 15(1), 1904.
- [thakur] Thakur et al., „Judging the Judges: Evaluating Alignment and Vulnerabilities in LLMs-as-Judges“, arXiv 2406.12624.
- [tripathi] Tripathi et al., „Pairwise or Pointwise? Evaluating Feedback Protocols for Bias in LLM-Based Evaluation“, COLM 2025.
- [udcg] Trappolini, Cuconasu et al., „Redefining Retrieval Evaluation in the Era of LLMs“, arXiv 2510.21440, 2025.
- [urbano] Urbano, Lima & Hanjalic, „Statistical Significance Testing in Information Retrieval: An Empirical Analysis of Type I, Type II and Type III Errors“, SIGIR 2019.
- [vanmiltenburg] van Miltenburg, van der Lee & Krahmer, „Preregistering NLP research“, NAACL 2021.
- [zheng] Zheng et al., „Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena“, NeurIPS 2023 D&B.

[adlakha]: https://arxiv.org/abs/2307.16877
[ares]: https://arxiv.org/abs/2311.09476
[arabzadeh]: https://arxiv.org/abs/2109.00062
[atil]: https://arxiv.org/abs/2408.04667
[beir]: https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/65b9eea6e1cc6bb9f0cd2a47751a186f-Abstract-round2.html
[bell-jones]: https://research-information.bris.ac.uk/ws/files/34439622/FixedvsRandom.pdf
[bergen]: https://aclanthology.org/2024.findings-emnlp.449
[bes4rag]: https://ceur-ws.org/Vol-4112/14_main_long.pdf
[carterette]: https://doi.org/10.1145/2094072.2094076
[cohen-1960]: https://doi.org/10.1177/001316446002000104
[cohen-1988]: https://doi.org/10.4324/9780203771587
[cuconasu]: https://arxiv.org/abs/2401.14887
[demsar]: https://www.jmlr.org/papers/v7/demsar06a.html
[diciccio-efron]: https://projecteuclid.org/journals/statistical-science/volume-11/issue-3/Bootstrap-confidence-intervals/10.1214/ss/1032280214.full
[dpr]: https://aclanthology.org/2020.emnlp-main.550
[erag]: https://arxiv.org/abs/2404.13781
[faiss]: https://github.com/facebookresearch/faiss/wiki/Faiss-indexes
[fieller]: https://academic.oup.com/jrsssb/article/16/2/175/7026708
[field-welsh]: https://academic.oup.com/jrsssb/article-abstract/69/3/369/7109361
[haldar]: https://arxiv.org/abs/2510.27106
[holm]: https://www.semanticscholar.org/paper/A-Simple-Sequentially-Rejective-Multiple-Test-Holm/b0ebbcf713b3ddf3f94325bc58dc39ff76fdc412
[jarvelin]: https://doi.org/10.1145/582415.582418
[jin]: https://proceedings.iclr.cc/paper_files/paper/2025/file/5df5b1f121c915d8bdd00db6aac20827-Paper-Conference.pdf
[krippendorff]: https://doi.org/10.1111/j.1468-2958.2004.tb00738.x
[lakens-2017]: https://pmc.ncbi.nlm.nih.gov/articles/PMC5502906/
[lakens-2018]: https://doi.org/10.1177/2515245918770963
[leto]: https://arxiv.org/abs/2411.07396
[lin-yang]: https://arxiv.org/abs/1807.05798
[lost-middle]: https://aclanthology.org/2024.tacl-1.9
[mirage]: https://arxiv.org/abs/2504.17137
[mmteb]: https://arxiv.org/abs/2502.13595
[mteb-maint]: https://arxiv.org/abs/2506.21182
[mteb-search]: https://raw.githubusercontent.com/embeddings-benchmark/mteb/2.19.3/mteb/models/search_wrappers.py
[muggeo]: https://onlinelibrary.wiley.com/doi/10.1002/sim.1545
[nakagawa]: https://pmc.ncbi.nlm.nih.gov/articles/PMC5636267
[panickssery]: https://arxiv.org/abs/2404.13076
[ragas]: https://aclanthology.org/2024.eacl-demo.16/
[rahmani]: https://arxiv.org/abs/2405.07767
[repliqa]: https://arxiv.org/abs/2406.11811
[rmcorr]: https://www.frontiersin.org/articles/10.3389/fpsyg.2017.00456/full
[sakai-2016]: https://link.springer.com/article/10.1007/s10791-015-9273-z
[smucker]: https://dl.acm.org/doi/10.1145/1321440.1321528
[spearman]: https://doi.org/10.2307/1412159
[thakur]: https://arxiv.org/abs/2406.12624
[tripathi]: https://arxiv.org/abs/2504.14716
[udcg]: https://arxiv.org/abs/2510.21440
[urbano]: https://arxiv.org/abs/1905.11096
[vanmiltenburg]: https://aclanthology.org/2021.naacl-main.51
[zheng]: https://arxiv.org/abs/2306.05685
