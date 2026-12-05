# Reference check (2026-12-05)

All 45 cited references in `paper/references.bib` were checked: the work exists, the bibliographic details
(authors, title, venue, volume, pages, year, DOI) match a published record, and the sentence that cites it says
something the source supports. Checks used web searches against publisher pages, PubMed Central, arXiv,
AAAI, Kaggle, Mendeley Data, SSRN and GitHub records; some publisher pages could not be opened from the build
environment, so for those entries the details come from indexed records and citing papers.

## Corrections made

| Ref. | Problem | Change |
|---|---|---|
| Wen et al. 2020 [14] | The text gave "32 studies, leakage in half" and a simulation with validation balanced accuracy 1.00 vs 0.75–0.80 on test sets. The review of 32 studies and "more than half may have suffered from data leakage" are confirmed; the simulation figures could not be confirmed. | Sentence now says only what the abstract states: 32 studies, more than half may have suffered from leakage and reported biased performance. Simulation numbers removed. |
| Roberts et al. 2021 [11]; Varoquaux & Cheplygina 2022 [12] | One sentence cited both for two claims. Roberts supports the duplicate/overlap claim ("Frankenstein datasets"); Varoquaux & Cheplygina support the leakage claim (separate all test data before any processing). | Split into two sentences, each with its own citation. |
| Nickparvar [36], Bhuvaji [37] | Cited for "several collections are compilations". Only Nickparvar's set is a compilation (figshare + SARTAJ + Br35H); Bhuvaji's is the SARTAJ source. | Sentence now says the Kaggle set [36] combines the figshare set [2], the SARTAJ set [37] and a third public set. |
| Alvarez-Melis & Jaakkola 2018 [33] | Cited for "explanations vary with sampling and segmentation". The paper shows that LIME and SHAP explanations are unstable under small input changes. | Both sentences now state the instability claim; the dependence on segmentation and seed is stated without that citation. |
| BDNeuro-MRI, Mendeley Version 7 [39] | Author placeholder, no year. | Authors from the Version 7 records (SSRN preprint and the curation repository, both giving DOI 10.17632/zwr4ntf94j.7): Hira, Sara, Bithee, Hossain, Ahmed, Towsif, Hasan, Uddin; year 2026. |
| Mendeley Version 1 [38] | Authors unverified. | Confirmed: Md Irfanul Kabir Hira, Md Sohag Hossain, Mst Moriom Akter Bithee (2025); 12,064 images, 80/20 split. |
| Naeini et al. 2015 [24] | No DOI. | Added DOI 10.1609/aaai.v29i1.9602 (pages 2901–2907 confirmed). |
| Ribeiro et al. 2016 [31] | Nested double quotes in the title. | Inner quotes made single. |

## Confirmed without change
Louis 2021 (Neuro-Oncology 23(8):1231–1251); Cheng 2015 (PLoS ONE 10(10):e0140381; 3,064 slices, 233 patients);
Deepak & Ameer 2019 (CBM 111:103345); Swati et al. 2019 (CMIG 75:34–46, seven authors); Badža & Barjaktarović 2020
(Appl. Sci. 10(6):1999); Tummala et al. 2022 (Curr. Oncol. 29(10):7498–7511; ViT ensemble about 98.7% on figshare);
Gürsoy & Kaya 2024 (CBM 180:108971; 93.68% on 10,847 images); Kapoor & Narayanan 2023 (Patterns 4(9):100804);
Shi et al. 2021 (IJCAI pp. 1548–1554); Bhuvaji et al. 2020 (Kaggle DOI 10.34740/KAGGLE/DSV/1183165, five authors);
Alvarez-Melis & Jaakkola 2018 (arXiv:1806.08049, ICML WHI workshop); and the standard method papers (Guo, Gal,
Tan, Kipf, Veličković, Vaswani, Dosovitskiy, Hu, Kendall, Ovadia, Brier, Müller, Szegedy, Selvaraju,
Chattopadhay, Zeiler, Petsiuk, Adebayo, Lundberg, Paszke, Fey, Loshchilov, Smith, Wang, Efron), each cited for
the method it introduced.

## Still worth a final look before submission
- Mendeley Data has newer versions (8 and 9) of the dataset record; the paper cites Version 1 (data used) and
  Version 7 (de-duplicated release). Keep both DOIs as they are.
- `chaki2023dataport` stays in the .bib file but is not cited, so it does not print.
- Import the .bib into a reference manager (Zotero, Mendeley) once, which re-checks every DOI against Crossref.
