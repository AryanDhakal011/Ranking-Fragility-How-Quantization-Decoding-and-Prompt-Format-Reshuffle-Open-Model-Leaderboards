# Claims ledger

| Claim | Evidence | Generator or figure | Macro | Author verification |
| --- | --- | --- | --- | --- |
| Headline decisive-pair reversal | results/processed/paper_metrics.parquet and rank_metrics.parquet | scripts/run_analysis.py, headline.pdf | dprrHeadline | Pending |
| Headline posterior-weighted reversal | results/processed/paper_metrics.parquet and rank_metrics.parquet | scripts/run_analysis.py, headline.pdf | weightedHeadline | Pending |
| Headline Kendall tau-b and interval | results/processed/paper_metrics.parquet | scripts/run_analysis.py, kendall_heatmaps.pdf | tauHeadline, tauHeadlineLo, tauHeadlineHi | Pending |
| Headline regret and interval | results/processed/paper_metrics.parquet | scripts/run_analysis.py, reversal_regret.pdf | regretHeadline, regretHeadlineLo, regretHeadlineHi | Pending |
| Headline top-choice agreement | results/processed/paper_metrics.parquet | scripts/run_analysis.py | topHeadline | Pending |
| Matched-reference scoring difference | results/processed/scoring_sensitivity.parquet | scripts/run_analysis.py | scoringContrast | Pending |
| CPU–GPU prediction agreement and accuracy delta | results/calibration/parity.json | scripts/compare_parity.py, backend_noise.pdf | cpuGpuMinAgreement, cpuGpuMaxAgreement, cpuGpuConstrainedDelta, cpuGpuStrictDelta, cpuGpuLenientDelta | Pending author initials |
| One-slot GPU repeat | results/calibration/audit-v13.json | scripts/audit_calibration_v12.py, backend_noise.pdf | oneSlotMinAgreement, oneSlotMaxAgreement | Pending updated pilot |
| Five-model roster and parameter range | configs/models.yaml and configs/artifacts.json | table_models.tex | Design metadata | Pending author initials |
| Paired interval coverage | results/calibration/interval-coverage-v13.jsonl | scripts/check_interval_coverage_v13.py, table_coverage.tex | Diagnostic coverage table | Pending updated pilot |

The manuscript's generated estimates use scripts/make_paper_assets.py. The author initials each quantitative claim after comparing the prose with the cited record.
