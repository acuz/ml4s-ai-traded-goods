# Data sources

What is in this folder, where it comes from, and what to watch out for. Files were downloaded on
1 Nov 2026 (Waugh), 9 Nov 2026 (Eurostat) and 10 Nov 2026 (other descriptions). Large files are not in git; they are in the
[shared data folder](https://alumnisssup-my.sharepoint.com/:f:/g/personal/angelo_cuzzola_santannapisa_it/IgDshrALD8WXSrAqrbUxrzv1Ae9r0-d6hxhwUbsLkM_e8u8?e=2dITY9).

| Source | In this repo | Licence |
|---|---|---|
| [1. Waugh (2026) classification of US 10-digit codes](#1-waugh-2026-classification-of-us-10-digit-codes) | `waugh/` | MIT |
| [2. EU Combined Nomenclature (CN8) codes and descriptions](#2-eu-combined-nomenclature-cn8) | `eurostat/` | Eurostat reuse policy (free, cite the source) |
| [3. Eurostat Comext bulk trade data](#3-eurostat-comext-bulk-trade-data) | no, shared folder | Eurostat reuse policy |
| [4. US Census international trade API](#4-us-census-international-trade-api) | no, download yourself | Public domain (CC0) |
| [5. Product descriptions for other classifications](#5-product-descriptions-for-other-classifications) | `descriptions/` | see the table in section 5 |
| [6. Other sources, not checked in detail](#6-other-sources-not-checked-in-detail) | no | see each |

---

## 1. Waugh (2026) classification of US 10-digit codes

**What.** An LLM-based classification (Claude) of US trade product codes by their relevance to the
construction and operation of AI data centres. Each code gets a relevance level (High / Medium / Low),
a confidence score, one of nine functional categories, a short "specific use" and the model's reasoning.

**Provider.** Michael E. Waugh, repository [tradewartracker/ai-trade-index](https://github.com/tradewartracker/ai-trade-index).

**Files** (copied unchanged from `data-input/` in that repository; identical to upstream commit `0ecdd89`, 8 Nov 2026):

| File | Rows | Codes | Relevance |
|---|---|---|---|
| `waugh/hs10_classification_final_v3.csv` | 19,424 | US import codes (HTSUS, 10 digits) | 655 High, 2,582 Medium, 16,187 Low |
| `waugh/hs10_classification_exports_final.csv` | 4,693 | US export codes (Schedule B, 10 digits) not in the import list | 174 High, 683 Medium, 3,836 Low |

Columns: `relevance`, `confidence` (0–100), `primary_category`, `specific_use`, `reasoning`, `hs10_code`,
`description` (Census long description). The import file also has `naics_code` and `naics_description`,
which the model saw as extra context.

Categories: Compute_Hardware, Networking_Telecom, Cooling_HVAC, Electrical_Power, Building_Structure,
Fire_Safety_Security, Specialty_Materials, Maintenance_Operations, Not_DC_Related.

**Coverage.** Codes that appear in US Census monthly trade data (the paper uses 2013 to March 2026).
US only; no EU codes.

**Format.** CSV, UTF-8, comma-separated, with a header. `reasoning` and `description` are quoted free text.

**Licence and citation.** MIT licence, Copyright (c) 2026 tradewartracker; the notice is in
`waugh/LICENSE` and must stay with the files. Please cite:

- Waugh, Michael E. 2026. "Trade in AI-Related Products." Federal Reserve Bank of Minneapolis
  *Quarterly Review* 46 (1). https://doi.org/10.21034/qr.4612
- Also circulated as NBER Working Paper 35053, https://www.nber.org/papers/w35053

**How to get it.** `git clone https://github.com/tradewartracker/ai-trade-index`, files in `data-input/`.
The upstream repo also has a combined file, `hs10_classification_imports_exports.csv` (24,118 rows), the
classifier code and the full prompt (see `HS10_CLASSIFIER_DOCUMENTATION.md` there and the paper's appendix).

**Quirks.**
- `hs10_code` was stored as a number, so codes in chapters 01–09 lost their leading zero and have
  9 digits (1,809 import rows, 483 export rows). Pad to 10 digits before matching.
- "Relevance" means relevance to AI data centres, so the High set includes power, cooling and building
  inputs (cables, transformers, structural steel), not only goods that contain AI.
- US 10-digit codes are national subdivisions of the 6-digit HS. They do not map one-to-one to EU
  8-digit codes; only the first 6 digits are shared internationally.
- The classification is a single model run; the author reports repeated runs as "broadly stable".

---

## 2. EU Combined Nomenclature (CN8)

**What.** The EU's 8-digit goods classification, used for EU trade statistics and customs. The first
6 digits are the international HS; digits 7–8 are EU subdivisions.

**Provider.** Eurostat (Comext metadata), on behalf of the European Commission.

**Files** (all tab-separated, no header, downloaded 9 Nov 2026):

| File | Content |
|---|---|
| `eurostat/CN.txt` | All CN codes at every level (2, 4, 6, 8 digits) since 1988: `code`, `valid_from`, `valid_to`, `description` |
| `eurostat/CN_New_2026.txt`, `eurostat/CN_Close_2026.txt` | Codes opened and closed on 1 Jan 2026 (same columns) |
| `eurostat/CN8-PRED-SUCC.txt` | Year-to-year concordance of CN8 codes: `predecessor`, its validity, `P`, `successor`, its validity |
| `eurostat/PARTNERS_ISO.txt` | Country codes (ISO alpha-2) used for reporters and partners in the bulk trade files, with validity and names |
| `eurostat/FLOW.txt`, `TRADE_TYPE.txt`, `STATISTICAL_PROCEDURES.txt`, `SUPPL_UNIT.txt` | Code lists for the other columns of the bulk trade files (section 3) |

**Coverage and granularity.** 9,780 numeric 8-digit codes are valid on 31 Dec 2025, 9,793 on 1 Jan 2026.
The CN changes every 1 January.

**Format.** Plain text, tab-separated. Dates are `dd/mm/yyyy`; `31/12/2500` means "still valid".
Line endings are mixed (some files CRLF, some LF). All are UTF-8 except `SUPPL_UNIT.txt`, which is Latin-1.

**Licence and citation.** Eurostat reuse policy: statistical data and metadata may be reused, commercially
or not, provided the source is acknowledged (Commission Decision 2011/833/EU,
https://ec.europa.eu/eurostat/help/copyright-notice). Cite as: Eurostat, Comext,
"Classifications and relations", downloaded 9 Nov 2026.

**How to get it.** Eurostat bulk download, folder
`comext/COMEXT_METADATA/CLASSIFICATIONS_AND_RELATIONS/` at
https://ec.europa.eu/eurostat/api/dissemination/files/?sort=1&dir=comext%2FCOMEXT_METADATA%2FCLASSIFICATIONS_AND_RELATIONS
(subfolders `CLASSIFICATIONS/ENGLISH` and `RELATIONS`). No login. Other concordances in `RELATIONS/`
(CN8 to CPA, BEC, SITC) are there too.

**Quirks.**
- The descriptions are Eurostat's shortened texts. The legally binding CN, with full descriptions and
  explanatory notes, is published each year as a Commission Implementing Regulation amending Annex I to
  Council Regulation (EEC) No 2658/87 (on EUR-Lex).
- Codes ending in `XX` (9,804 lines) are not real products: they hold confidential trade or trade not
  allocated to a subheading.
- Many CN8 descriptions only make sense with their parent headings (e.g. "Other"). Build the full path
  from the 2-, 4- and 6-digit lines.
- `CN8-PRED-SUCC.txt` only covers codes that changed; unchanged codes are not listed.

---

## 3. Eurostat Comext bulk trade data

**What.** EU international trade in goods: value and quantity by reporting member state, partner country,
CN8 product and flow (import/export).

**Provider.** Eurostat, Comext database.

**Files.** One 7-Zip archive per period, `full_v2_YYYYMM.7z`; month `52` is the annual total
(e.g. `full_v2_202552.7z` = year 2025, 97.5 MB compressed). Not in git. The 2025 annual file is in the
shared data folder.

**Coverage and granularity.** All EU member states as reporters; all partner countries; CN8 products;
monthly and annual. Monthly files were available up to Aug 2026 when checked (1 Nov 2026).

**Format.** The archive holds one comma-separated file with a header (`full_202552.dat`, 817 MB,
9.8 million rows for 2025). Columns:

| Column | Meaning |
|---|---|
| `REPORTER` | EU member state reporting the trade (ISO alpha-2; Greece is `GR`) |
| `PARTNER` | Partner country (ISO alpha-2, see `eurostat/PARTNERS_ISO.txt`) |
| `TRADE_TYPE` | `I` intra-EU, `E` extra-EU (`eurostat/TRADE_TYPE.txt`) |
| `PRODUCT_NC` | CN8 code (or a confidential / total code, see quirks) |
| `PRODUCT_SITC`, `PRODUCT_CPA21`, `PRODUCT_CPA22`, `PRODUCT_BEC`, `PRODUCT_BEC5`, `PRODUCT_SECTION` | The same product in other classifications |
| `FLOW` | `1` import, `2` export |
| `STAT_PROCEDURE` | `1` normal, `2` inward processing, `3` outward processing, `9` not from customs declarations |
| `SUPPL_UNIT` | Supplementary unit (e.g. `PST` = items, `NO_SU` = none) |
| `PERIOD` | `YYYYMM`; `YYYY52` = annual |
| `VALUE_EUR`, `VALUE_NAC` | Value in euro and in national currency |
| `QUANTITY_KG`, `QUANTITY_SUPPL_UNIT` | Net mass and quantity in the supplementary unit |

**Licence and citation.** Eurostat reuse policy (see section 2). Cite as: Eurostat, Comext,
"EU trade since 2002 by CN8", bulk file `full_v2_YYYYMM.7z`, downloaded on the date you used.

**How to get it.**
https://ec.europa.eu/eurostat/api/dissemination/files/?file=comext%2FCOMEXT_DATA%2FPRODUCTS%2Ffull_v2_202552.7z
(change `202552` for other periods; list of files:
https://ec.europa.eu/eurostat/api/dissemination/files/?sort=1&dir=comext%2FCOMEXT_DATA%2FPRODUCTS).
No login. Open with 7-Zip (`7z x`) or the Python package `py7zr`.

**Quirks.**
- One reporter × partner × product × flow can have several rows, one per `STAT_PROCEDURE`. Sum over it
  (or keep it) but do not drop the column and treat the rows as duplicates.
- `PRODUCT_NC` = `TOTAL` gives totals; codes ending in `XX` (e.g. `851762XX`) hold confidential trade
  that is not shown at 8 digits.
- Values and quantities can have decimals.
- Each year's file uses that year's CN; use `eurostat/CN8-PRED-SUCC.txt` to link codes across years.
- The United Kingdom has not been a reporter since 2021; in the 2025 file it appears only as partner `GB`.

---

## 4. US Census international trade API

**What.** Monthly US imports and exports by 10-digit product code and partner country. This is the
trade data Waugh (2026) uses.

**Provider.** US Census Bureau.

**Endpoints.**
- Imports: `https://api.census.gov/data/timeseries/intltrade/imports/hs` (product variable `I_COMMODITY`, HTSUS codes)
- Exports: `https://api.census.gov/data/timeseries/intltrade/exports/hs` (product variable `E_COMMODITY`, Schedule B codes)
- Useful variables: `COMM_LVL` (`HS2`, `HS4`, `HS6`, `HS10`), `CTY_CODE`, `CTY_NAME`, `time` (`YYYY-MM`),
  `GEN_VAL_MO` (general imports, USD), `CON_VAL_MO` (imports for consumption), `ALL_VAL_MO` (exports, USD),
  `*_QY1_MO` and `UNIT_QY1` (quantities). Full list: add `/variables.json` to the endpoint.

**Coverage and granularity.** Monthly, by 10-digit code and country (and by customs district).

**Format.** JSON (a list of rows; the first row is the header).

**Licence and citation.** Public domain (the API catalogue lists CC0 1.0). The Census API terms ask
apps to state: "This product uses the Census Bureau Data API but is not endorsed or certified by the
Census Bureau."

**How to get it.** Each student needs a free API key: https://api.census.gov/data/key_signup.html
(email address only). Without a key the API redirects to an error page. Keep the key out of git
(e.g. in a `.env` file, which is ignored).

**Quirks.**
- Import codes (HTSUS) and export codes (Schedule B) are different 10-digit systems that share the first 6 digits.
- Codes are revised over time; a code can disappear from later months.

---

## 5. Product descriptions for other classifications

**What.** Code lists with descriptions for classifications that also have public trade flows at the
same level of detail, so a classifier trained or tested on one can be applied to the flows of another.
Downloaded 10 Nov 2026 and converted to UTF-8 CSV; nothing else was changed.

| File | Codes | Language | Matching trade flows | Source | Licence |
|---|---|---|---|---|---|
| `descriptions/us_hts_2026-11.csv` | US imports, HTS 10 digits (all levels, with indent) | EN | US Census API (section 4) | USITC, hts.usitc.gov | US government work, public domain (to be confirmed) |
| `descriptions/us_scheduleb_2026.csv` | US exports, Schedule B 10 digits | EN, upper case, abbreviated | US Census API | Census Bureau | US government work, public domain (to be confirmed) |
| `descriptions/eu_taric10_2025-06-30.csv` | EU TARIC 10 digits, valid on 30 Jun 2025 (all levels) | EN | Spain (AEAT), extra-EU imports at 10 digits; not shared yet | UK Trade Tariff API, Northern Ireland tariff (= EU tariff) | Open Government Licence v3 (to be confirmed) |
| `descriptions/uk_cn8_hmrc_2026-08.csv` | UK 8-digit codes, Aug 2026 | EN | HMRC, uktradeinfo.com | HMRC commodity master (SMKA12) | Open Government Licence v3 |
| `descriptions/ca_hs10_statcan_2026-09.csv` | Canada imports, HS 10 digits, with validity dates since 1988 | EN + FR | Statistics Canada CIMT | StatCan, inside the CIMT import files | Statistics Canada Open Licence (to be confirmed) |
| `descriptions/ch_tn8_2025_en.csv` | Switzerland 8 digits, codes used in 2025 | EN | Swiss customs (BAZG) open data | Taken from the 2025 rows of the BAZG import file | opendata.swiss: free use, commercial use only with permission |
| `descriptions/br_ncm_pt_2026-11.csv` | Brazil NCM, all levels | PT | Comex Stat API | Siscomex NCM table | open government data (to be confirmed) |
| `descriptions/br_ncm8_en_comexstat_2025.csv` | Brazil NCM 8 digits used in 2025 | EN, abbreviated | Comex Stat API | Comex Stat API | open government data (to be confirmed) |

**Coverage.** For each source we checked the codes that appear in recent flows against the list:

| Flows checked | Codes | With a description |
|---|---|---|
| EU Comext 2025 (CN8, against `eurostat/CN.txt`) | 9,776 | 100% |
| Spain Jan 2025 extra-EU imports (TARIC 10) | 8,752 | 99.4% (99.8% of value) |
| UK Aug 2026 exports (8 digits) | 7,716 | 99.7% (the rest are chapter-99 special codes) |
| Canada 2025 imports (HS10) | 10,540 | 100% |
| Switzerland 2025 imports (8 digits) | 6,915 | 100% |
| Brazil 2025 imports / exports (NCM8) | 8,759 / 8,007 | 99.9% / 99.7% |

US flows were not checked (the API needs a key).

**Quirks.**
- Many leaf lines only make sense with their parents ("Other", "- Horses:"). Build the full path from
  `indent` (US, EU) or from the code prefixes (Brazil). The Swiss and UK texts are self-contained.
- EU TARIC descriptions use `|` for a line break (e.g. `10|kg`). `suffix` 80 marks a real code line;
  other suffixes are grouping lines.
- Canadian descriptions are cut at about 80 characters and heavily abbreviated. A code can have several rows
  with different validity periods; pick the one valid in your month.
- Swiss and UK codes match the EU CN8 codes only in part: all share HS6, but the national digits differ.
- US import (HTS) and export (Schedule B) codes are different systems below HS6.
- The Swiss flow file has a few rows with unbalanced quotes; a strict CSV reader drops them.

---

## 6. Other sources, not checked in detail

Listed for completeness. Their access and licences have not been verified for redistribution, so
nothing from them is in the repo.

| Source | Granularity | Access |
|---|---|---|
| UN Comtrade+ (national tariff lines) | National codes, by partner | Free key (comtradeplus.un.org), limits per call |
| CEPII BACI | HS 6-digit, all country pairs, annual | Free download, cepii.fr |
| Japan Customs "commodity by country" | 9 digits (HS6 + 3 national) | e-Stat (www.e-stat.go.jp) |
| Taiwan Customs (CCC) | 11 digits | Customs-Port-Trade Single Window; bulk by country not confirmed |
| WTO list of AI-related goods | ~100 HS 6-digit codes (World Trade Report 2025) | https://data.wto.org/dataset/wto_ai, download by hand |
