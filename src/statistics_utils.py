"""
Verification statistics of the SWPC 3-day Kp forecasts and their baselines.

The input is a paired dataset: a dict with 'obs' and one array per forecast
in FORECASTS, each shape (n_days, 24). Row i is one issue day and column j is
the same 3-hour target slot in every array (lead 3j+3 hours from the start of
the forecast table).

There are two equivalent ways to compute the statistics:

- verification_statistics(data): directly, on one (resampled) dataset.
- statistics_from_totals(totals): from per-day additive totals (day_totals),
  for many resamples at once. Every statistic depends on the data only
  through sums over slots, so the totals of a resample are the sum of the
  per-day totals of its days. fast_bootstrap uses this with
  resample_utils.circular_block_totals.

In each lead bucket, a slot is used only if the observation and every
forecast are finite there (the same slots for every forecast).
"""

import numpy as np
import pandas as pd

import src.resample_utils as ru

LEADS = [f'{3*(i+1)}hrKp' for i in range(24)]
FORECASTS = ['SWPC', 'persistence', 'recurrence']
BASELINES = ['persistence', 'recurrence']
# Lead buckets, labelled by forecast day of the SWPC table
# (3-27 h, 27-51 h, 51-75 h after issue)
BUCKETS = {'day 1': slice(0, 8), 'day 2': slice(8, 16),
           'day 3': slice(16, 24), 'all': slice(0, 24)}
# SWPC G-scale: the reports tag 5- (4.67) as G1, 6- as G2, 7- as G3
THRESHOLDS = {'G1': 5 - 1/3, 'G2': 6 - 1/3, 'G3': 7 - 1/3}
TOL = 0.01  # GFZ stores thirds as 4.667, the SWPC sheet as 4.67

BINARY_SCORES = ['HSS', 'POD', 'FAR', 'FB']
# Statistics reported for each forecast
REPORTED = (['RMSE', 'MAE', 'ME', 'PE']
            + [f'{s} {g}' for g in THRESHOLDS for s in BINARY_SCORES])
# Statistics differenced as SWPC - baseline (|ME| in place of ME)
DIFFERENCED = ['RMSE', 'MAE', '|ME|', 'PE'] + REPORTED[4:]


def exceeds(values, threshold):
    """Kp at or above a G-scale threshold, allowing for 2 vs 3 decimals."""

    return values >= threshold - TOL


def binary_scores(forecast_event, observed_event):
    """
    Contingency-table scores of one forecast, per slot (exact matching).

    From hits a, false alarms b, misses c and correct negatives d:
    HSS = 2(ad - bc) / [(a + c)(c + d) + (a + b)(b + d)], POD = a / (a + c),
    POFD = b / (b + d), TSS = POD - POFD (true skill statistic, also
    Peirce / Hanssen-Kuipers), FAR = b / (a + b), FB = (a + b) / (a + c).
    Undefined ratios are NaN (0/0) or inf (x/0); TSS is NaN when POD or
    POFD is.

    Parameters
    ----------
    forecast_event, observed_event: numpy.ndarray of bool
        Same shape; True where the event is forecast / observed.

    Returns
    -------
    dict
        'HSS', 'TSS', 'POD', 'POFD', 'FAR', 'FB' -> numpy.float64.
    """

    a = float(np.sum(forecast_event & observed_event))
    b = float(np.sum(forecast_event & ~observed_event))
    c = float(np.sum(~forecast_event & observed_event))
    d = float(np.sum(~forecast_event & ~observed_event))
    with np.errstate(divide='ignore', invalid='ignore'):
        pod = np.float64(a) / (a + c)
        pofd = np.float64(b) / (b + d)
        return {'HSS': (np.float64(2 * (a * d - b * c))
                        / ((a + c) * (c + d) + (a + b) * (b + d))),
                'TSS': pod - pofd,
                'POD': pod,
                'POFD': pofd,
                'FAR': np.float64(b) / (a + b),
                'FB': np.float64(a + b) / (a + c)}


def forecast_metrics(forecast, observed, observed_events):
    """
    Every metric of one forecast against the observations.

    Parameters
    ----------
    forecast, observed: numpy.ndarray
        Same shape, finite values only.
    observed_events: dict
        G-level -> exceeds(observed, THRESHOLDS[level]).

    Returns
    -------
    dict
        'RMSE', 'MAE', 'ME', 'PE' (= 1 - MSE / Var(obs), population
        variance), 'MSE', '|ME|', and '<score> <level>' for each binary
        score and G-level.
    """

    error = forecast - observed
    mse = np.mean(error ** 2)
    metrics = {'RMSE': np.sqrt(mse), 'MAE': np.mean(np.abs(error)),
               'ME': np.mean(error), 'PE': 1 - mse / np.var(observed),
               'MSE': mse}
    metrics['|ME|'] = abs(metrics['ME'])
    for level, threshold in THRESHOLDS.items():
        scores = binary_scores(exceeds(forecast, threshold),
                               observed_events[level])
        for score, value in scores.items():
            metrics[f'{score} {level}'] = value
    return metrics


def valid_slots(data, cols):
    """True where the observation and every forecast are finite."""

    valid = np.isfinite(data['obs'][:, cols])
    for name in FORECASTS:
        valid &= np.isfinite(data[name][:, cols])
    return valid


def verification_statistics(data):
    """
    All verification statistics of one paired dataset.

    Parameters
    ----------
    data: dict of numpy.ndarray
        'obs' and one array per forecast, each shape (n_days, 24).

    Returns
    -------
    pandas.Series
        Indexed by (bucket, metric, forecast). Per bucket: REPORTED for
        each forecast; for each baseline, the skill score 'SS'
        (forecast 'SWPC vs <baseline>', 1 - MSE_SWPC / MSE_baseline) and
        'Δ<metric>' for each of DIFFERENCED (forecast
        'SWPC − <baseline>', SWPC minus baseline).
    """

    out = {}
    for bucket, cols in BUCKETS.items():
        valid = valid_slots(data, cols)
        observed = data['obs'][:, cols][valid]
        observed_events = {level: exceeds(observed, t)
                           for level, t in THRESHOLDS.items()}

        metrics = {name: forecast_metrics(data[name][:, cols][valid],
                                          observed, observed_events)
                   for name in FORECASTS}

        for name in FORECASTS:
            for metric in REPORTED:
                out[(bucket, metric, name)] = metrics[name][metric]
        for base in BASELINES:
            out[(bucket, 'SS', f'SWPC vs {base}')] = (
                1 - metrics['SWPC']['MSE'] / metrics[base]['MSE'])
            for metric in DIFFERENCED:
                out[(bucket, f'Δ{metric}', f'SWPC − {base}')] = (
                    metrics['SWPC'][metric] - metrics[base][metric])

    result = pd.Series(out)
    result.index.names = ['bucket', 'metric', 'forecast']
    return result


def total_columns():
    """MultiIndex (bucket, source, total) of the day_totals columns."""

    columns = []
    for bucket in BUCKETS:
        columns += [(bucket, 'obs', 'n'), (bucket, 'obs', 'sum'),
                    (bucket, 'obs', 'sum sq')]
        columns += [(bucket, 'obs', f'events {level}')
                    for level in THRESHOLDS]
        for name in FORECASTS:
            columns += [(bucket, name, 'sum e'), (bucket, name, 'sum e2'),
                        (bucket, name, 'sum |e|')]
            columns += [(bucket, name, f'events {level}')
                        for level in THRESHOLDS]
            columns += [(bucket, name, f'hits {level}')
                        for level in THRESHOLDS]
    return pd.MultiIndex.from_tuples(columns,
                                     names=['bucket', 'source', 'total'])


TOTAL_COLUMNS = total_columns()
COLUMN = {key: i for i, key in enumerate(TOTAL_COLUMNS)}


def day_totals(data):
    """
    Per-issue-day sums that every verification statistic is built from.

    Parameters
    ----------
    data: dict of numpy.ndarray
        'obs' and one array per forecast, each shape (n_days, 24).

    Returns
    -------
    numpy.ndarray
        Shape (n_days, len(TOTAL_COLUMNS)). Slots dropped by the
        valid-slot rule contribute 0, so the array is finite.
    """

    out = np.zeros((len(data['obs']), len(TOTAL_COLUMNS)))

    def put(key, values):
        out[:, COLUMN[key]] = values

    for bucket, cols in BUCKETS.items():
        valid = valid_slots(data, cols)
        obs = np.where(valid, data['obs'][:, cols], 0.0)

        put((bucket, 'obs', 'n'), valid.sum(axis=1))
        put((bucket, 'obs', 'sum'), obs.sum(axis=1))
        put((bucket, 'obs', 'sum sq'), (obs ** 2).sum(axis=1))
        observed_events = {level: valid & exceeds(obs, t)
                           for level, t in THRESHOLDS.items()}
        for level in THRESHOLDS:
            put((bucket, 'obs', f'events {level}'),
                observed_events[level].sum(axis=1))

        for name in FORECASTS:
            forecast = np.where(valid, data[name][:, cols], 0.0)
            error = forecast - obs
            put((bucket, name, 'sum e'), error.sum(axis=1))
            put((bucket, name, 'sum e2'), (error ** 2).sum(axis=1))
            put((bucket, name, 'sum |e|'), np.abs(error).sum(axis=1))
            for level, t in THRESHOLDS.items():
                forecast_events = valid & exceeds(forecast, t)
                put((bucket, name, f'events {level}'),
                    forecast_events.sum(axis=1))
                put((bucket, name, f'hits {level}'),
                    (forecast_events & observed_events[level]).sum(axis=1))
    return out


def statistics_from_totals(totals):
    """
    All verification statistics from summed totals, for many resamples.

    Var(obs) = sum(o^2)/N - (sum(o)/N)^2, misses c = observed events - hits,
    false alarms b = forecast events - hits, d = N - a - b - c.

    Parameters
    ----------
    totals: numpy.ndarray
        Shape (n_resamples, len(TOTAL_COLUMNS)), or (len(TOTAL_COLUMNS),)
        for one dataset: column sums of day_totals over the days of each
        resample.

    Returns
    -------
    pandas.DataFrame
        One row per resample, columns (bucket, metric, forecast) as in
        verification_statistics.
    """

    totals = np.atleast_2d(totals)

    def get(*key):
        return totals[:, COLUMN[key]]

    out = {}
    with np.errstate(divide='ignore', invalid='ignore'):
        for bucket in BUCKETS:
            n = get(bucket, 'obs', 'n')
            mean_obs = get(bucket, 'obs', 'sum') / n
            var_obs = get(bucket, 'obs', 'sum sq') / n - mean_obs ** 2

            metrics = {}
            for name in FORECASTS:
                mse = get(bucket, name, 'sum e2') / n
                m = {'RMSE': np.sqrt(mse),
                     'MAE': get(bucket, name, 'sum |e|') / n,
                     'ME': get(bucket, name, 'sum e') / n,
                     'PE': 1 - mse / var_obs, 'MSE': mse}
                m['|ME|'] = np.abs(m['ME'])
                for level in THRESHOLDS:
                    a = get(bucket, name, f'hits {level}')
                    b = get(bucket, name, f'events {level}') - a
                    c = get(bucket, 'obs', f'events {level}') - a
                    d = n - a - b - c
                    m[f'HSS {level}'] = (2 * (a * d - b * c)
                                         / ((a + c) * (c + d)
                                            + (a + b) * (b + d)))
                    m[f'POD {level}'] = a / (a + c)
                    m[f'POFD {level}'] = b / (b + d)
                    m[f'TSS {level}'] = m[f'POD {level}'] - m[f'POFD {level}']
                    m[f'FAR {level}'] = b / (a + b)
                    m[f'FB {level}'] = (a + b) / (a + c)
                metrics[name] = m

            for name in FORECASTS:
                for metric in REPORTED:
                    out[(bucket, metric, name)] = metrics[name][metric]
            for base in BASELINES:
                out[(bucket, 'SS', f'SWPC vs {base}')] = (
                    1 - metrics['SWPC']['MSE'] / metrics[base]['MSE'])
                for metric in DIFFERENCED:
                    out[(bucket, f'Δ{metric}', f'SWPC − {base}')] = (
                        metrics['SWPC'][metric] - metrics[base][metric])

    result = pd.DataFrame(out)
    result.columns.names = ['bucket', 'metric', 'forecast']
    return result


def fast_bootstrap(totals, block_length, n_resamples, seed=None,
                   chunk_size=1000):
    """
    Circular block bootstrap of every verification statistic.

    Same resamples (and random stream) as
    resample_utils.block_bootstrap(data, verification_statistics, ...)
    with the same seed, but computed from the per-day totals.

    Parameters
    ----------
    totals: numpy.ndarray
        day_totals(data).
    block_length: int
        Block length l in issue days.
    n_resamples: int
        Number of resamples B.
    seed: int, numpy.random.Generator or None
        Seed for numpy.random.default_rng.
    chunk_size: int
        Resamples per matrix multiply in circular_block_totals.

    Returns
    -------
    pandas.DataFrame
        Shape (n_resamples, number of statistics), index 'resample'.
    """

    samples = statistics_from_totals(ru.circular_block_totals(
        totals, block_length, n_resamples, seed=seed,
        chunk_size=chunk_size))
    samples.index.name = 'resample'
    return samples
