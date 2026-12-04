# December 4, 2026 candidate release

The models were trained from scratch on 6,638 jointly observed RBI/FBIL
fixing sessions from January 4, 1999 through December 4, 2026. The
[exact input](../../data/rbi_fbil_f14bbb0.csv) is identified in
[release.json](release.json) by its Git blob and SHA-256.

The comparison uses four chronological validation folds and the final historical
audit block. Each model uses the same origins and published outcomes per
currency and horizon. The audit has 98 origins per currency. Its 30-session
target can mature through December 4. The audit extends a previously examined
period. Scores from forecasts issued in production are tracked separately.

[Scorecard](scorecard.csv) reports MAE in INR per quoted unit and the percentage
reduction in MAE versus last rate. [Diagnostics](diagnostics.csv) contains fold
scores, and [paired forecasts](evaluation_forecasts.csv.gz) contain each
prediction, baseline, and observed rate. The included weights are the final
full-snapshot fits. The reported errors come from earlier fits trained within
each fold.

The existing selection criteria chose Ridge (alpha 10,000) for USD and last
rate for EUR, GBP, and JPY. USD's Ridge improved mean relative MAE by 0.29%
across the three audit horizons. The USD LSTM gained 0.49% on that block,
while Ridge had the stronger preceding validation performance.

To reproduce the candidate using the repository's Python 3.11 environment,
use TensorFlow CPU 2.21.0, Keras 3.15.1, NumPy 2.3.5, pandas 2.3.3,
scikit-learn 1.7.2, and joblib 1.5.2.

```bash
python retrain_release.py --snapshot data/rbi_fbil_f14bbb0.csv --output reports/session_20261204
```
