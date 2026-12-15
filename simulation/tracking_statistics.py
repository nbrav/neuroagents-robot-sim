"""Angular tracking error, trimmed RMSE and cross-correlation lag."""
import numpy as np


def tracking_statistics(trials, sample_period_s):
    """Pool error samples, but estimate lag separately for each complete trial.

    Each trial represents a series_id, with columns ideal_x/y then real_x/y.
    Positive lag means the measured angle follows the command. The 95% metric
    trims by absolute error; it is NOT a 95% confidence interval.
    """
    if not np.isfinite(sample_period_s) or sample_period_s <= 0:
        raise ValueError('Sampling period must be positive')
    arrays = [np.asarray(t, dtype=float) for t in trials]
    if not arrays or any(t.ndim != 2 or len(t) < 1 or t.shape[1] < 4 or
                         not np.all(np.isfinite(t[:, :4])) for t in arrays):
        raise ValueError('Supply nonempty finite trial arrays with >=1 row and >=4 columns')
    errors = np.concatenate([t[:, 2:4]-t[:, :2] for t in arrays])
    result = {'samples': len(errors), 'series_count': len(arrays),
              'sample_period_ms': 1000*sample_period_s,
              'rmse_95_definition': 'RMSE after retaining samples at or below the per-axis 95th percentile of absolute error; not a confidence interval',
              'lag_definition': 'Full unnormalized demeaned cross-correlation, per trial; mean over valid trials. Tracking lag, not identified communication latency.'}
    for i, name in enumerate(['x', 'y']):
        error = errors[:, i]
        threshold = np.percentile(np.abs(error), 95)
        kept = error[np.abs(error) <= threshold]
        lags = []
        for trial in arrays:
            ideal = trial[:, i]-np.mean(trial[:, i])
            actual = trial[:, i+2]-np.mean(trial[:, i+2])
            if np.linalg.norm(ideal) < 1e-10 or np.linalg.norm(actual) < 1e-10:
                continue  # Correlation gives no identifiable lag for a constant signal.
            corr = np.correlate(actual, ideal, mode='full')
            lags.append(int(np.arange(-len(trial)+1, len(trial))[np.argmax(corr)]))
        mean = float(np.mean(lags)) if lags else None
        rounded = int(round(mean)) if mean is not None else None
        result[name] = {
            'rmse_deg': float(np.sqrt(np.mean(error**2))),
            'rmse_lowest_error_95pct_deg': float(np.sqrt(np.mean(kept**2))),
            'max_abs_error_deg': float(np.max(np.abs(error))),
            'lag_steps_per_series': lags,
            'mean_lag_steps': mean,
            'rounded_mean_lag_steps': rounded,
            'mean_lag_ms': mean*sample_period_s*1000 if mean is not None else None,
            'rounded_mean_lag_ms': rounded*sample_period_s*1000 if rounded is not None else None,
            'undefined_lag_series': len(arrays)-len(lags),
        }
    return result
