"""
Circular block (CB) bootstrap for forecast verification statistics.

The resampling unit is one row per issue day. Rows must be consecutive issue
days in time order. Keep days with a missing report as NaN rows rather than
dropping them, so that a block of l rows always spans l calendar days.

Every forecast is resampled with the same row indices (a paired bootstrap):
put all forecasts in one DataFrame, or pass a dict of equal-length datasets,
and compare them inside the statistic function. Subsets (storm/quiet time,
season, lead-time bucket) are also taken inside the statistic function, on
each resampled dataset.
"""

import numbers

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


def validate_block_length(n, block_length):
    """Raises ValueError unless n >= 1 and 1 <= block_length <= n."""

    if not isinstance(n, numbers.Integral) or n < 1:
        raise ValueError(f'n must be a positive integer, got {n}')
    if (not isinstance(block_length, numbers.Integral)
            or not 1 <= block_length <= n):
        raise ValueError(
            f'block_length must be an integer in [1, {n}], got {block_length}')


def circular_block_starts(n, block_length, rng):
    """
    Draws the block starts of one circular block bootstrap resample.

    Parameters
    ----------
    n: int
        Number of rows in the original series.
    block_length: int
        Number of consecutive rows in each block, 1 <= block_length <= n.
    rng: numpy.random.Generator
        Random number generator.

    Returns
    -------
    starts: numpy.ndarray
        Shape (ceil(n / block_length),). Start row of each block, drawn
        uniformly from 0..n-1. The last block is cut short so that the
        resample has exactly n rows.
    """

    validate_block_length(n, block_length)

    return rng.integers(0, n, size=-(-n // block_length))


def circular_block_indices(n, block_length, rng):
    """
    Draws the row indices of one circular block bootstrap resample.

    Block starts are drawn uniformly from 0..n-1. Each block is block_length
    consecutive rows and wraps from the last row back to the first. Blocks
    are joined until there are at least n indices, then cut to length n.

    Parameters
    ----------
    n: int
        Number of rows in the original series.
    block_length: int
        Number of consecutive rows in each block, 1 <= block_length <= n.
    rng: numpy.random.Generator
        Random number generator.

    Returns
    -------
    idx: numpy.ndarray
        Shape (n,). Row positions of the resampled series.
    """

    starts = circular_block_starts(n, block_length, rng)
    idx = (starts[:, None] + np.arange(block_length)) % n

    return idx.ravel()[:n]


def circular_block_weights(n, block_length, starts):
    """
    Number of times each row appears in a circular block resample.

    Builds the row indices exactly as circular_block_indices does (blocks
    wrap with mod n, joined and cut to n rows) and counts them with
    np.bincount. A batch of resamples is counted in one call by offsetting
    resample r's indices by r * n.

    Parameters
    ----------
    n: int
        Number of rows in the original series.
    block_length: int
        Block length used to draw the starts.
    starts: numpy.ndarray
        Shape (n_resamples, n_blocks) or (n_blocks,). Block starts from
        circular_block_starts, one row per resample, with
        n_blocks = ceil(n / block_length) and every start in 0..n-1.

    Returns
    -------
    numpy.ndarray
        Shape (n_resamples, n) or (n,). Integer weights summing to n.
    """

    validate_block_length(n, block_length)
    starts = np.asarray(starts)
    single = starts.ndim == 1
    starts = np.atleast_2d(starts)
    if starts.ndim != 2:
        raise ValueError(
            f'starts must be 1-D or 2-D, got shape {starts.shape}')
    n_resamples, n_blocks = starts.shape

    if n_blocks != -(-n // block_length):
        raise ValueError(
            f'starts must have ceil(n / block_length) = '
            f'{-(-n // block_length)} blocks per resample, got shape '
            f'{starts.shape}')
    if starts.size and (starts.min() < 0 or starts.max() >= n):
        raise ValueError(f'starts must lie in [0, {n - 1}]')

    idx = (starts[:, :, None] + np.arange(block_length)) % n
    idx = idx.reshape(n_resamples, -1)[:, :n]
    offsets = (np.arange(n_resamples) * n)[:, None]
    weights = np.bincount((idx + offsets).ravel(),
                          minlength=n_resamples * n).reshape(n_resamples, n)

    return weights[0] if single else weights


def circular_block_totals(totals, block_length, n_resamples, seed=None,
                          chunk_size=1000):
    """
    Column totals of circular block bootstrap resamples of a table of
    additive per-row quantities.

    For statistics that depend on the data only through sums over rows
    (counts, sums, sums of squares, contingency counts), the statistic of
    a resample is a function of these totals. Computing them as
    weights @ totals is much faster than building each resampled dataset.

    The block starts come from the same random stream as block_bootstrap,
    so with the same seed, resample b here sums exactly the rows that
    resample b of block_bootstrap selects. (Each chunk's starts are drawn
    in one call; numpy's Generator.integers gives the same numbers as
    one call per resample. The tests check this against block_bootstrap.)

    Parameters
    ----------
    totals: array-like
        Shape (n, k). Row i holds the additive quantities of row i of the
        original series (missing rows as zeros, not NaN).
    block_length: int
        Block length l in rows.
    n_resamples: int
        Number of resamples B.
    seed: int, numpy.random.Generator or None
        Seed for numpy.random.default_rng.
    chunk_size: int
        Resamples per matrix multiply (memory is chunk_size * n floats).

    Returns
    -------
    numpy.ndarray
        Shape (n_resamples, k). Row b is the column totals of resample b.
    """

    totals = np.asarray(totals, dtype=float)
    if totals.ndim != 2:
        raise ValueError(f'totals must be 2-D, got shape {totals.shape}')
    if not np.isfinite(totals).all():
        raise ValueError('totals must be finite; use zeros for missing rows')
    if not isinstance(n_resamples, numbers.Integral) or n_resamples < 1:
        raise ValueError(
            f'n_resamples must be a positive integer, got {n_resamples}')
    if not isinstance(chunk_size, numbers.Integral) or chunk_size < 1:
        raise ValueError(
            f'chunk_size must be a positive integer, got {chunk_size}')

    n = totals.shape[0]
    validate_block_length(n, block_length)
    n_blocks = -(-n // block_length)
    rng = np.random.default_rng(seed)
    out = np.empty((n_resamples, totals.shape[1]))

    for first in range(0, n_resamples, chunk_size):
        size = min(chunk_size, n_resamples - first)
        starts = rng.integers(0, n, size=(size, n_blocks))
        weights = circular_block_weights(n, block_length, starts)
        out[first:first + size] = weights.astype(float) @ totals

    return out


def data_length(data):
    """
    Returns the number of rows in a dataset.

    Parameters
    ----------
    data: numpy.ndarray, pandas.DataFrame, pandas.Series or dict
        A dict must hold datasets that all have the same number of rows.

    Returns
    -------
    n: int
    """

    if isinstance(data, dict):
        if len(data) == 0:
            raise ValueError('data dict is empty')
        lengths = {key: data_length(value) for key, value in data.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(
                f'datasets in data must have the same length, got {lengths}')
        return next(iter(lengths.values()))

    if isinstance(data, (np.ndarray, pd.DataFrame, pd.Series)):
        return len(data)

    raise TypeError(f'unsupported data type {type(data).__name__}')


def take_rows(data, idx):
    """
    Selects rows of a dataset by position.

    pandas objects keep their original index labels, so a resampled
    DataFrame can repeat labels. Dates in the index or columns stay
    attached to their rows, which lets the statistic take seasonal subsets.

    Parameters
    ----------
    data: numpy.ndarray, pandas.DataFrame, pandas.Series or dict
        A dict is resampled entry by entry with the same idx.
    idx: numpy.ndarray
        Row positions.

    Returns
    -------
    Same type as data.
    """

    if isinstance(data, dict):
        return {key: take_rows(value, idx) for key, value in data.items()}
    if isinstance(data, np.ndarray):
        return data[idx]
    if isinstance(data, (pd.DataFrame, pd.Series)):
        return data.iloc[idx]

    raise TypeError(f'unsupported data type {type(data).__name__}')


def statistic_to_series(result):
    """
    Converts the output of a statistic function to a pandas Series.

    Parameters
    ----------
    result: scalar, dict or pandas.Series
        A scalar is named 'statistic'. A Series with a MultiIndex keeps it.

    Returns
    -------
    pandas.Series
    """

    if isinstance(result, pd.Series):
        return result
    if isinstance(result, dict):
        return pd.Series(result, dtype=float)
    if isinstance(result, (numbers.Number, np.number)):
        return pd.Series({'statistic': result}, dtype=float)

    raise TypeError(
        'statistic must return a scalar, dict or pandas.Series, '
        f'got {type(result).__name__}')


def block_bootstrap(data, statistic, block_length, n_resamples, seed=None,
                    progress=False):
    """
    Computes a statistic on circular block bootstrap resamples of a dataset.

    All datasets in data are resampled with the same indices, so statistics
    that compare forecasts are paired. Resample b depends only on seed and b,
    so a run with more resamples starts with the same resamples as a run
    with fewer (useful for checking convergence in n_resamples).

    Parameters
    ----------
    data: numpy.ndarray, pandas.DataFrame, pandas.Series or dict
        One row per issue day, in time order with no gaps.
    statistic: callable
        statistic(resampled_data) -> scalar, dict or pandas.Series.
    block_length: int
        Block length l in rows (issue days).
    n_resamples: int
        Number of resamples B.
    seed: int, numpy.random.Generator or None
        Seed for numpy.random.default_rng.
    progress: bool
        Show a tqdm progress bar.

    Returns
    -------
    samples: pandas.DataFrame
        Shape (n_resamples, number of statistics). Row b holds the
        statistics of resample b. Columns are the statistic names.
    """

    if not isinstance(n_resamples, numbers.Integral) or n_resamples < 1:
        raise ValueError(
            f'n_resamples must be a positive integer, got {n_resamples}')

    n = data_length(data)
    rng = np.random.default_rng(seed)

    rows = []
    for _ in tqdm(range(n_resamples), disable=not progress):
        idx = circular_block_indices(n, block_length, rng)
        rows.append(statistic_to_series(statistic(take_rows(data, idx))))

    samples = pd.DataFrame(rows).reset_index(drop=True)
    samples.index.name = 'resample'

    return samples


def autocovariance(x, max_lag):
    """
    Biased sample autocovariance of a series that may contain NaNs.

    NaN values are treated as missing: their deviation from the mean is set
    to zero, so they add nothing to any lag product. Every lag is divided
    by the number of non-NaN values (the biased estimator, which keeps the
    autocovariance positive semi-definite and tapers it at long lags).

    Parameters
    ----------
    x: array-like
        Series in time order with no gaps (missing values as NaN).
    max_lag: int
        Largest lag, 0 <= max_lag < len(x).

    Returns
    -------
    numpy.ndarray
        Shape (max_lag + 1,). Element k is the autocovariance at lag k.
    """

    x = np.asarray(x, dtype=float)
    valid = ~np.isnan(x)
    n_valid = valid.sum()

    if n_valid < 2:
        raise ValueError('x needs at least 2 non-NaN values')
    if not isinstance(max_lag, numbers.Integral) or not 0 <= max_lag < len(x):
        raise ValueError(
            f'max_lag must be an integer in [0, {len(x) - 1}], got {max_lag}')

    deviation = np.where(valid, x - x[valid].mean(), 0.0)

    return np.array([deviation[k:] @ deviation[:len(x) - k]
                     for k in range(max_lag + 1)]) / n_valid


def autocorrelation(x, max_lag):
    """
    Sample autocorrelation function of a series that may contain NaNs.

    Parameters
    ----------
    x: array-like
        Series in time order with no gaps (missing values as NaN).
    max_lag: int
        Largest lag.

    Returns
    -------
    numpy.ndarray
        Shape (max_lag + 1,). Element k is the autocorrelation at lag k,
        so element 0 is 1. See autocovariance for the estimator.
    """

    acov = autocovariance(x, max_lag)

    if acov[0] == 0:
        raise ValueError('x is constant, its autocorrelation is undefined')

    return acov / acov[0]


def decorrelation_length(acf, threshold=np.exp(-1)):
    """
    First lag at which an autocorrelation function drops below a threshold.

    Parameters
    ----------
    acf: array-like
        Autocorrelation at lags 0, 1, 2, ...
    threshold: float
        Default 1/e.

    Returns
    -------
    int or None
        Smallest lag k >= 1 with acf[k] < threshold, or None if the ACF
        stays at or above the threshold for every lag given.
    """

    below = np.flatnonzero(np.asarray(acf)[1:] < threshold)

    return int(below[0]) + 1 if len(below) else None


def flat_top_window(t):
    """
    Politis-Romano trapezoidal flat-top lag window.

    1 for |t| <= 1/2, falls linearly to 0 at |t| = 1, 0 beyond.
    """

    t = np.abs(np.asarray(t, dtype=float))

    return np.clip(2 * (1 - t), 0, 1)


def politis_white_block_length(x):
    """
    Politis-White automatic block length for the circular block bootstrap.

    Follows Politis & White (2004, Econometric Reviews 23, 53-70) with the
    correction of Patton, Politis & White (2009, Econometric Reviews 28,
    372-375). The estimate is the block length that minimizes the mean
    squared error of the bootstrap variance of the sample mean, so it is a
    guide for statistics that behave like means.

    1. Bandwidth: m_hat is the smallest lag m such that the next K_N
       autocorrelations, lags m+1..m+K_N, are all below
       c * sqrt(log10(n) / n) in absolute value (c = 2,
       K_N = max(5, ceil(sqrt(log10(n))))). Then M = 2 * m_hat, capped
       at m_max = ceil(sqrt(n)) + K_N.
    2. With the flat-top window lambda and autocovariance R(k):
       G = sum_{|k|<=M} lambda(k/M) |k| R(k) and
       g0 = sum_{|k|<=M} lambda(k/M) R(k).
    3. b = (2 G^2 / D)^(1/3) n^(1/3) with D = (4/3) g0^2, kept between 1
       and min(3 sqrt(n), n/3).

    Parameters
    ----------
    x: array-like
        Series in time order with no gaps. NaNs are handled as in
        autocovariance.

    Returns
    -------
    float
        Estimated block length in rows, not rounded.
    """

    x = np.asarray(x, dtype=float)
    n = len(x)
    k_n = max(5, int(np.ceil(np.sqrt(np.log10(n)))))
    m_max = int(np.ceil(np.sqrt(n))) + k_n
    b_max = min(3 * np.sqrt(n), n / 3)

    if m_max + k_n >= n:
        raise ValueError(f'x is too short ({n} values)')

    acov = autocovariance(x, m_max + k_n)
    if acov[0] == 0:
        raise ValueError('x is constant, its block length is undefined')
    acf = acov / acov[0]
    critical = 2 * np.sqrt(np.log10(n) / n)

    insignificant = np.abs(acf) < critical
    m_hat = m_max
    for m in range(m_max + 1):
        if insignificant[m + 1:m + 1 + k_n].all():
            m_hat = m
            break
    big_m = min(2 * m_hat, m_max)

    if big_m == 0:
        return 1.0

    lags = np.arange(1, big_m + 1)
    weights = flat_top_window(lags / big_m)
    big_g = 2 * np.sum(weights * lags * acov[lags])
    g0 = acov[0] + 2 * np.sum(weights * acov[lags])
    d_cb = 4 / 3 * g0 ** 2

    b = (2 * big_g ** 2 / d_cb) ** (1 / 3) * n ** (1 / 3)

    return float(np.clip(b, 1, b_max))


def as_columns(x):
    """
    A series or a set of series as a 2-D float array, one series per column.

    Parameters
    ----------
    x: array-like
        Shape (n,) or (n, k), in time order.

    Returns
    -------
    numpy.ndarray
        Shape (n, k), with k = 1 for 1-D input.
    """

    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError(f'x must be 1-D or 2-D, got {x.ndim}-D')
    if not np.isfinite(x).all():
        raise ValueError('x must be finite')

    return x


def circular_block_standard_error(x, block_length):
    """
    Circular block bootstrap SE of a linear statistic, in closed form.

    For a statistic that is (approximately) linear in the data,
    T = sum_t x_t, a CB resample of b = n / l blocks gives
    T* - T = sum of b independent block sums of the centred series, each
    block starting at a uniformly random position on the circle. Its
    variance is therefore
    (n / l) times the mean squared circular block sum. Applied to the
    influence series of a statistic, this is the delta-method version of the
    bootstrap SE, with no Monte Carlo noise. It is exact when l divides n;
    otherwise it ignores that the last block is cut short.

    Parameters
    ----------
    x: array-like
        Shape (n,) or (n, k): one series per column. Each column is
        centred on its mean here, so centred input is not required.
    block_length: int
        Block length l, 1 <= l <= n.

    Returns
    -------
    numpy.ndarray
        Shape (k,): the SE of sum_t x_t for each series.
    """

    x = as_columns(x)
    n = len(x)
    validate_block_length(n, block_length)
    x = x - x.mean(axis=0)

    wrapped = np.vstack([x, x[:block_length]])
    cumulative = np.vstack([np.zeros((1, x.shape[1])),
                            np.cumsum(wrapped, axis=0)])
    block_sums = cumulative[block_length:block_length + n] - cumulative[:n]

    return np.sqrt(n / block_length * np.mean(block_sums ** 2, axis=0))


def block_mean_variance(x, block_lengths):
    """
    Variance of overlapping block means, for a variance-time plot.

    For each block length l, the means of all n - l + 1 overlapping blocks
    (not wrapped) are formed and their variance (ddof=0) is returned. Under
    short-range dependence Var(block mean) falls like l^-1 at large l; under
    long-range dependence with memory exponent a in (0, 1) it falls like
    l^-a (Zhang, Lahiri and Nordman 2022, eq. 4).

    Parameters
    ----------
    x: array-like
        Shape (n,) or (n, k), in time order.
    block_lengths: sequence of int
        Each in [1, n].

    Returns
    -------
    numpy.ndarray
        Shape (len(block_lengths), k).
    """

    x = as_columns(x)
    n = len(x)
    for block_length in block_lengths:
        validate_block_length(n, block_length)

    cumulative = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])

    return np.array([((cumulative[b:] - cumulative[:-b]) / b).var(axis=0)
                     for b in block_lengths])


def local_whittle(x, n_frequencies, first_frequency=1, d_grid=None):
    """
    Local Whittle (Gaussian semiparametric) estimate of the memory parameter d.

    Robinson (1995): with periodogram I_j at the Fourier frequencies
    lambda_j = 2 pi j / n, j = first_frequency, ..., n_frequencies,
    d minimises R(d) = log(mean_j lambda_j^(2d) I_j) - 2 d mean_j log lambda_j.
    The spectrum behaves like lambda^(-2d) near zero: d = 0 for short-range
    dependence, 0 < d < 1/2 for long-range dependence. In the notation of
    Zhang, Lahiri and Nordman (2022) the memory exponent is alpha m = 1 - 2d,
    so long-range dependence is 0 < alpha m < 1. The asymptotic SE of d is
    1 / (2 sqrt(number of frequencies used)). Starting above j = 1 leaves out
    the lowest frequencies (the longest periods).

    Parameters
    ----------
    x: array-like
        Shape (n,) or (n, k), in time order.
    n_frequencies: int
        Highest frequency index used (the bandwidth m), 1 <= m <= n // 2.
    first_frequency: int
        Lowest frequency index used, 1 <= first_frequency <= n_frequencies.
    d_grid: array-like, optional
        Candidate values of d, searched exhaustively. Defaults to -0.49 to
        0.99 in steps of 0.001; an estimate on the edge of the grid means the
        minimum lies outside it.

    Returns
    -------
    tuple of (numpy.ndarray, float)
        d for each series, shape (k,), and its asymptotic SE.
    """

    x = as_columns(x)
    n = len(x)
    if (not isinstance(n_frequencies, numbers.Integral)
            or not 1 <= n_frequencies <= n // 2):
        raise ValueError(f'n_frequencies must be an integer in '
                         f'[1, {n // 2}], got {n_frequencies}')
    if (not isinstance(first_frequency, numbers.Integral)
            or not 1 <= first_frequency <= n_frequencies):
        raise ValueError(f'first_frequency must be an integer in '
                         f'[1, {n_frequencies}], got {first_frequency}')
    if d_grid is None:
        d_grid = np.arange(-0.49, 0.99 + 5e-4, 0.001)
    d_grid = np.asarray(d_grid, dtype=float)

    j = np.arange(first_frequency, n_frequencies + 1)
    periodogram = np.abs(np.fft.rfft(x - x.mean(axis=0), axis=0)[j]) ** 2
    log_frequency = np.log(2 * np.pi * j / n)

    weights = np.exp(2 * d_grid[:, None] * log_frequency)
    objective = (np.log(weights @ periodogram / len(j))
                 - 2 * d_grid[:, None] * log_frequency.mean())

    return d_grid[np.argmin(objective, axis=0)], 1 / (2 * np.sqrt(len(j)))


def finite_samples(samples):
    """
    Bootstrap samples as a DataFrame, with +-inf replaced by NaN.

    A statistic that is NaN or infinite in a resample (e.g. FB = (a+b)/(a+c)
    with no observed events) is undefined there. Treating both the same way
    keeps one infinite resample from turning a mean or quantile into
    inf or NaN.
    """

    return pd.DataFrame(samples).replace([np.inf, -np.inf], np.nan)


def degenerate_statistics(samples, max_invalid_fraction=0.01):
    """
    Flags statistics whose bootstrap distribution can't give a usable CI.

    - 'zero SE': the statistic has the same value in every resample where
      it is defined (e.g. POD = 0 for a forecast that never hits a rare
      event), so its CI collapses to a point.
    - 'undefined in x% of resamples': NaN or +-inf in more than
      max_invalid_fraction of resamples. This fraction is a property of
      the bootstrap distribution, not Monte Carlo noise, so it does not
      shrink as the number of resamples grows; the CI of the remaining
      resamples is conditional on the statistic being defined.

    Parameters
    ----------
    samples: pandas.DataFrame or pandas.Series
        Bootstrap samples, one row per resample.
    max_invalid_fraction: float
        Largest acceptable fraction of undefined resamples.

    Returns
    -------
    pandas.DataFrame
        One row per statistic. Columns 'invalid fraction', 'zero SE'
        (bool), 'often undefined' (bool) and 'flag' (a description, '' if
        the statistic is fine).
    """

    samples = finite_samples(samples)
    invalid = samples.isna().mean()
    spread = samples.std(ddof=1)
    scale = samples.abs().max().fillna(0).clip(lower=1)
    zero_se = (spread.fillna(0) <= 1e-12 * scale) & (invalid < 1)
    often_undefined = invalid > max_invalid_fraction

    flags = []
    for name in samples.columns:
        parts = []
        if zero_se[name]:
            parts.append('zero SE')
        if often_undefined[name]:
            parts.append(f'undefined in {invalid[name]:.1%} of resamples')
        flags.append('; '.join(parts))

    return pd.DataFrame({'invalid fraction': invalid, 'zero SE': zero_se,
                         'often undefined': often_undefined,
                         'flag': flags}, index=samples.columns)


def percentile_interval(samples, confidence=0.95):
    """
    Percentile bootstrap confidence interval of each statistic.

    Undefined samples, NaN or +-inf (e.g. a skill score undefined in a
    resample with no storms), are ignored.

    Parameters
    ----------
    samples: pandas.DataFrame or pandas.Series
        Bootstrap samples, one row per resample.
    confidence: float
        Confidence level, 0 < confidence < 1.

    Returns
    -------
    pandas.DataFrame
        Columns 'lower' and 'upper', one row per statistic.
    """

    if not 0 < confidence < 1:
        raise ValueError(f'confidence must be in (0, 1), got {confidence}')

    samples = finite_samples(samples)
    alpha = 1 - confidence
    interval = samples.quantile([alpha / 2, 1 - alpha / 2]).T
    interval.columns = ['lower', 'upper']

    return interval


def bootstrap_summary(samples, estimate=None, confidence=0.95,
                      max_invalid_fraction=0.01):
    """
    Summarizes bootstrap samples of each statistic.

    Undefined samples (NaN or +-inf) are left out of every column, and
    'n_valid' says how many resamples each row is based on.

    Parameters
    ----------
    samples: pandas.DataFrame or pandas.Series
        Bootstrap samples, one row per resample.
    estimate: scalar, dict, pandas.Series or None
        Statistic computed on the original (not resampled) data. Added as
        the first column when given.
    confidence: float
        Confidence level of the percentile interval.
    max_invalid_fraction: float
        Passed to degenerate_statistics for the 'flag' column.

    Returns
    -------
    pandas.DataFrame
        One row per statistic. Columns 'estimate' (if given), 'mean',
        'std' (the bootstrap standard error), 'lower', 'upper', 'n_valid'
        (number of defined samples) and 'flag' (see degenerate_statistics;
        '' if the statistic is fine).
    """

    samples = finite_samples(samples)

    summary = pd.DataFrame({'mean': samples.mean(),
                            'std': samples.std(ddof=1),
                            'n_valid': samples.notna().sum()})
    summary = summary.join(percentile_interval(samples, confidence))
    summary['flag'] = degenerate_statistics(
        samples, max_invalid_fraction)['flag']
    summary = summary[['mean', 'std', 'lower', 'upper', 'n_valid', 'flag']]

    if estimate is not None:
        estimate = statistic_to_series(estimate)
        summary.insert(0, 'estimate', estimate.reindex(summary.index))

    return summary
