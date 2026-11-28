# Capstone documentation standards — compliance audit

Sources: `docs/course/guidelines.pdf`, `docs/course/interim_report_brief.md`,
`docs/course/orientation_deck.pptx`, and the official rubric in
`docs/course/problem_statement.md`. Checked on 28 November 2026 after the
rename to **Rajeesh Vengilatt**.

| Standard | Status | Evidence |
|---|---|---|
| Submit two files: report PDF + executed notebook HTML | ✅ | `Rajeesh_Vengilatt_MotorWatch_InterimReport.pdf`, `Rajeesh_Vengilatt_MotorWatch_Notebook.html`, `Rajeesh_Vengilatt_MotorWatch_FinalReport.pdf` |
| Interim sections in rubric order (registration → EDA → preparation → model building with tracking) | ✅ | Interim §§2–5 |
| Final sections in rubric order (registration → EDA → preparation → model building → deployment → GitHub Actions → output evaluation → insights) | ✅ | Final §§2–8 with explicit headings |
| Step-by-step reasoning, not just outputs | ✅ | Methodology paragraphs in every technical section; interpretation after each table/figure |
| EDA presented in clean tabular form | ✅ | Interim Table 2; Final Table 2 |
| Figures/tables numbered, titled, legible axes and legends | ✅ | Interim: 6 figures, 8 tables; Final: 5 figures, 13 tables; 200 dpi figures with titles |
| Numbers shown to two decimal places | ✅ | Main-body figures rounded to 2 dp; full precision remains in the notebook and JSON records |
| No raw code in the main body; code and large outputs in appendix | ✅ | Code only in Appendix B of both PDFs; full code in the notebook |
| Report professional and concise, ideally ≤25 pages | ✅ | Interim 11 pages; Final 13 pages |
| Final section of actionable insights and recommendations | ✅ | Interim §6; Final §9 |
| Appendices for supplementary material | ✅ | Appendices A–D (interim), A–E (final): commands, code, rubric traceability, evidence index, model card, data dictionary |
| Numbered pages and consistent formatting | ✅ | Chrome PDF with A4 page-number footer |
| Notebook executed end-to-end with all outputs visible | ✅ | 16 code cells, 0 empty, 0 errors; 11 inline figures |
| Notebook exported to HTML from the executed `.ipynb` | ✅ | `notebooks/Rajeesh_Vengilatt_MotorWatch_Notebook.html` |
| Source noted for external data/resources | ✅ | Notebook §1 states the dataset supplied with the capstone brief; references in both reports |
| File naming `<LearnerName>_<ProjectName>_InterimReport.pdf` and `<LearnerName>_<ProjectName>_Notebook.html` | ✅ | `Rajeesh_Vengilatt_MotorWatch_*` files in the Drive `upload/` folders |
| Plagiarism avoided; external work cited | ✅ | Numbered references in both PDFs |

## Gaps found and fixed during this audit

1. Learner name was `Raj`; renamed to **Rajeesh Vengilatt** in both reports and the notebook, and new correctly named deliverables were created.
2. Technical sections lacked an explicitly labelled **Methodology** subsection — added to all four interim technical sections and all seven final technical sections.
3. The final report did not have separate explicit headings for **Data Preparation**, **Model Deployment**, **Automated GitHub Actions Workflow** and **Output Evaluation** — restructured.
4. Metrics were shown to four decimals — rounded to two decimals in the body, with a note that full precision is in the machine records.
5. Generated PDFs/HTML/notebooks, `reports/` and copied course specs were tracked in git — now gitignored (files remain locally). A tracked `models/engine_build_info.json` preserves the workflow commit-back evidence.

## Still to confirm (administrative, not documentation standard)

- Programme / cohort on the two covers.
- Exact interim and final deadline dates (assumed 28 Nov 2026 and 4 Jan 2027).
