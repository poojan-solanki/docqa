# Assignment 03 — Downloaded Resources & PDFs

All files live under `resources/`.

## Summary

| Folder | Source | Contents | Size |
|---|---|---|---:|
| `research_papers/` | arXiv (`1911.10683`, `2005.11401`) | 2 real multi-page research paper PDFs | 2.30 MB |
| `india_seaports_pdfs/` | `shipmin.gov.in` & `vpt.shipping.gov.in` | 8 official Indian seaport & MoPSW PDFs (cargo tables, annual report, scanned doc, valuation report, circular) | 36.22 MB |
| `sec_edgar_10k/` | `jlohding/sp500-edgar-10k` (`data/2022.parquet`) | 12 S&P 500 2022 Form 10-K filings (JSON) | 3.27 MB |
| `pubtabnet/` | `apoidea/pubtabnet-html` (`validation` split) | 50 complex table PNGs + 50 ground-truth HTML tables | 1.27 MB |
| `docvqa/` | `nielsr/docvqa_1200_examples` (`test` split) | 60 scanned Q&A records (23 unique PNGs) + OCR words & bboxes | 22.05 MB |

**Total:** 65.11 MB

## Real PDFs — Research Papers (`research_papers/`)

| File | Size (MB) | Pages | Avg Chars/Page | Low-Text (<80) Pages |
|---|---:|---:|---:|---:|
| `pubtabnet_1911.10683.pdf` | 1.45 | 11 | 4015 | 0 |
| `rag_2005.11401.pdf` | 0.84 | 19 | 3634 | 0 |

## Real PDFs — Indian Seaports & MoPSW (`india_seaports_pdfs/`)

| File | Size (MB) | Pages | Avg Chars/Page | Low-Text (<80) Pages |
|---|---:|---:|---:|---:|
| `mopsw_annual_report_2024_25_en.pdf` | 16.46 | 176 | 2073 | 5 |
| `mopsw_major_ports_cargo_nov_2026.pdf` | 2.4 | 10 | 1331 | 0 |
| `mopsw_major_ports_cargo_oct_2026.pdf` | 2.33 | 10 | 1290 | 0 |
| `mopsw_non_major_ports_cargo_nov_2026.pdf` | 2.31 | 10 | 1232 | 0 |
| `mopsw_non_major_ports_cargo_oct_2026.pdf` | 2.25 | 10 | 1143 | 0 |
| `vpa_circular_dust_pollution_cargo.pdf` | 0.69 | 2 | 0 | 2 |
| `vpa_final_valuation_report.pdf` | 8.48 | 92 | 785 | 34 |
| `vpa_scanned_document_21.pdf` | 1.29 | 1 | 0 | 1 |

Source URLs for the Indian seaport PDFs are recorded in `india_seaports_pdfs/sources.json`.
