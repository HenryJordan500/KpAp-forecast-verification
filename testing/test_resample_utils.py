import numpy as np
import pandas as pd

import unittest
import numpy.testing as npt
import pandas.testing as pdt

import src.resample_utils as ru


class TestCircularBlockIndices(unittest.TestCase):

    def setUp(self):

        self.rng = np.random.default_rng(0)

    def test_shape_and_range(self):

        idx = ru.circular_block_indices(103, 7, self.rng)

        self.assertEqual(idx.shape, (103,))
        self.assertTrue(np.issubdtype(idx.dtype, np.integer))
        self.assertTrue(np.all((idx >= 0) & (idx < 103)))

    def test_blocks_are_consecutive_and_wrap(self):

        n, block_length = 20, 6
        for _ in range(50):
            idx = ru.circular_block_indices(n, block_length, self.rng)
            for start in range(0, n, block_length):
                block = idx[start:start + block_length]
                expected = (block[0] + np.arange(len(block))) % n
                npt.assert_array_equal(block, expected)

    def test_wraps_from_last_row_to_first(self):

        # With many draws, some block must start in the last rows and wrap
        n, block_length = 10, 4
        wrapped = False
        for _ in range(200):
            idx = ru.circular_block_indices(n, block_length, self.rng)
            if np.any(np.diff(idx[:block_length]) == -(n - 1)):
                wrapped = True
                break
        self.assertTrue(wrapped)

    def test_last_block_truncated(self):

        # 10 rows in blocks of 4: blocks 1-2 are full, block 3 keeps 2 rows
        idx = ru.circular_block_indices(10, 4, self.rng)
        last = idx[8:]
        npt.assert_array_equal(last, (last[0] + np.arange(2)) % 10)

    def test_block_length_one(self):

        idx = ru.circular_block_indices(50, 1, self.rng)

        self.assertEqual(len(idx), 50)
        self.assertTrue(np.all((idx >= 0) & (idx < 50)))

    def test_block_length_n_is_rotation(self):

        n = 12
        idx = ru.circular_block_indices(n, n, self.rng)

        npt.assert_array_equal(idx, (idx[0] + np.arange(n)) % n)

    def test_every_row_equally_likely(self):

        # The circular wrap gives every row the same chance of being drawn,
        # including the first and last rows (unlike a moving block bootstrap)
        n, block_length, n_draws = 30, 7, 20000
        counts = np.zeros(n)
        for _ in range(n_draws):
            counts += np.bincount(
                ru.circular_block_indices(n, block_length, self.rng),
                minlength=n)
        frequency = counts / (n_draws * n)

        npt.assert_allclose(frequency, 1 / n, rtol=0.05)

    def test_seed_reproducible(self):

        idx_a = ru.circular_block_indices(40, 5, np.random.default_rng(7))
        idx_b = ru.circular_block_indices(40, 5, np.random.default_rng(7))

        npt.assert_array_equal(idx_a, idx_b)

    def test_invalid_arguments(self):

        with self.assertRaises(ValueError):
            ru.circular_block_indices(10, 0, self.rng)
        with self.assertRaises(ValueError):
            ru.circular_block_indices(10, 11, self.rng)
        with self.assertRaises(ValueError):
            ru.circular_block_indices(0, 1, self.rng)
        with self.assertRaises(ValueError):
            ru.circular_block_indices(10, 2.5, self.rng)


class TestCircularBlockStarts(unittest.TestCase):

    def test_shape_and_range(self):

        starts = ru.circular_block_starts(103, 7, np.random.default_rng(0))

        self.assertEqual(starts.shape, (15,))
        self.assertTrue(np.all((starts >= 0) & (starts < 103)))

    def test_same_stream_as_indices(self):

        starts = ru.circular_block_starts(40, 6, np.random.default_rng(3))
        idx = ru.circular_block_indices(40, 6, np.random.default_rng(3))

        npt.assert_array_equal(idx[::6], starts)

    def test_invalid_arguments(self):

        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            ru.circular_block_starts(10, 0, rng)
        with self.assertRaises(ValueError):
            ru.circular_block_starts(10, 11, rng)
        with self.assertRaises(ValueError):
            ru.circular_block_starts(0, 1, rng)


class TestCircularBlockWeights(unittest.TestCase):

    def test_matches_bincount_of_indices(self):

        for n, block_length in [(30, 1), (30, 4), (30, 7), (30, 30),
                                (5055, 27)]:
            for seed in range(5):
                starts = ru.circular_block_starts(
                    n, block_length, np.random.default_rng(seed))
                idx = ru.circular_block_indices(
                    n, block_length, np.random.default_rng(seed))
                npt.assert_array_equal(
                    ru.circular_block_weights(n, block_length, starts),
                    np.bincount(idx, minlength=n))

    def test_known_wrap(self):

        # n = 10, blocks of 4 starting at 8 and 2, last block cut to 2
        # rows 8, 9, 0, 1 | 2, 3, 4, 5 | 9, 0 (start 9)
        weights = ru.circular_block_weights(10, 4, np.array([8, 2, 9]))

        npt.assert_array_equal(weights, [2, 1, 1, 1, 1, 1, 0, 0, 1, 2])

    def test_batch_matches_single(self):

        rng = np.random.default_rng(1)
        starts = np.array([ru.circular_block_starts(25, 3, rng)
                           for _ in range(6)])

        batch = ru.circular_block_weights(25, 3, starts)

        for row, single in zip(batch, starts):
            npt.assert_array_equal(row,
                                   ru.circular_block_weights(25, 3, single))
        npt.assert_array_equal(batch.sum(axis=1), 25)

    def test_invalid_starts(self):

        # 2 blocks where ceil(10 / 4) = 3 are needed
        with self.assertRaises(ValueError):
            ru.circular_block_weights(10, 4, np.array([[1, 9], [0, 0]]))
        with self.assertRaises(ValueError):
            ru.circular_block_weights(10, 4, np.array([0, 1, 10]))
        with self.assertRaises(ValueError):
            ru.circular_block_weights(10, 4, np.array([0, -1, 2]))
        with self.assertRaises(ValueError):
            ru.circular_block_weights(10, 4, np.zeros((2, 2, 3), dtype=int))
        with self.assertRaises(ValueError):
            ru.circular_block_weights(10, 11, np.array([0]))


class TestCircularBlockTotals(unittest.TestCase):

    def setUp(self):

        self.totals = np.random.default_rng(0).normal(size=(53, 4))

    def test_matches_summing_resampled_rows(self):

        for block_length in [1, 3, 5, 53]:
            result = ru.circular_block_totals(self.totals, block_length, 20,
                                              seed=7)
            rng = np.random.default_rng(7)
            for row in result:
                idx = ru.circular_block_indices(53, block_length, rng)
                npt.assert_allclose(row, self.totals[idx].sum(axis=0),
                                    rtol=1e-12, atol=1e-12)

    def test_matches_block_bootstrap(self):

        # One draw per chunk must give the same stream as block_bootstrap's
        # one draw per resample
        for block_length in [1, 2, 6, 27, 53]:
            for chunk_size in [1, 7, 1000]:
                samples = ru.block_bootstrap(
                    self.totals, lambda x: pd.Series(x.sum(axis=0)),
                    block_length=block_length, n_resamples=30, seed=2)
                result = ru.circular_block_totals(
                    self.totals, block_length, 30, seed=2,
                    chunk_size=chunk_size)
                npt.assert_allclose(result, samples.to_numpy(), rtol=1e-12,
                                    atol=1e-12)

    def test_chunk_size_does_not_change_result(self):

        a = ru.circular_block_totals(self.totals, 4, 25, seed=1,
                                     chunk_size=1)
        b = ru.circular_block_totals(self.totals, 4, 25, seed=1,
                                     chunk_size=7)
        c = ru.circular_block_totals(self.totals, 4, 25, seed=1)

        npt.assert_allclose(a, b, rtol=1e-12)
        npt.assert_allclose(a, c, rtol=1e-12)

    def test_nested_in_n_resamples(self):

        short = ru.circular_block_totals(self.totals, 4, 10, seed=5)
        long = ru.circular_block_totals(self.totals, 4, 30, seed=5)

        npt.assert_allclose(short, long[:10], rtol=1e-12)

    def test_integer_counts_stay_exact(self):

        counts = np.random.default_rng(3).integers(0, 9, size=(40, 3))

        result = ru.circular_block_totals(counts, 5, 10, seed=0)

        npt.assert_array_equal(result, np.round(result))

    def test_invalid_arguments(self):

        with self.assertRaises(ValueError):
            ru.circular_block_totals(np.zeros(10), 2, 5)
        with self.assertRaises(ValueError):
            ru.circular_block_totals(np.array([[1.0], [np.nan]]), 1, 5)
        with self.assertRaises(ValueError):
            ru.circular_block_totals(self.totals, 2, 0)
        with self.assertRaises(ValueError):
            ru.circular_block_totals(self.totals, 54, 5)
        for chunk_size in [0, -1, 2.5]:
            with self.assertRaises(ValueError):
                ru.circular_block_totals(self.totals, 2, 5,
                                         chunk_size=chunk_size)


class TestDataLength(unittest.TestCase):

    def test_array_and_pandas(self):

        self.assertEqual(ru.data_length(np.zeros((5, 3))), 5)
        self.assertEqual(ru.data_length(pd.DataFrame({'a': range(4)})), 4)
        self.assertEqual(ru.data_length(pd.Series(range(6))), 6)

    def test_dict(self):

        data = {'a': np.zeros(5), 'b': pd.DataFrame({'x': range(5)})}

        self.assertEqual(ru.data_length(data), 5)

    def test_dict_length_mismatch(self):

        with self.assertRaises(ValueError):
            ru.data_length({'a': np.zeros(5), 'b': np.zeros(4)})

    def test_empty_dict(self):

        with self.assertRaises(ValueError):
            ru.data_length({})

    def test_unsupported_type(self):

        with self.assertRaises(TypeError):
            ru.data_length([1, 2, 3])


class TestTakeRows(unittest.TestCase):

    def setUp(self):

        self.idx = np.array([3, 4, 0, 3])

    def test_array(self):

        data = np.arange(10).reshape(5, 2)

        npt.assert_array_equal(ru.take_rows(data, self.idx),
                               [[6, 7], [8, 9], [0, 1], [6, 7]])

    def test_dataframe_keeps_index_labels(self):

        dates = pd.date_range('2020-01-01', periods=5, freq='D')
        data = pd.DataFrame({'x': range(5)}, index=dates)

        result = ru.take_rows(data, self.idx)

        npt.assert_array_equal(result['x'], [3, 4, 0, 3])
        pdt.assert_index_equal(result.index, dates[self.idx])

    def test_series(self):

        data = pd.Series([10, 11, 12, 13, 14])

        npt.assert_array_equal(ru.take_rows(data, self.idx),
                               [13, 14, 10, 13])

    def test_dict_uses_same_indices(self):

        data = {'a': np.arange(5), 'b': pd.Series(np.arange(5) * 10)}

        result = ru.take_rows(data, self.idx)

        npt.assert_array_equal(result['a'], [3, 4, 0, 3])
        npt.assert_array_equal(result['b'], [30, 40, 0, 30])

    def test_unsupported_type(self):

        with self.assertRaises(TypeError):
            ru.take_rows([1, 2, 3], np.array([0]))


class TestStatisticToSeries(unittest.TestCase):

    def test_scalar(self):

        pdt.assert_series_equal(ru.statistic_to_series(2.5),
                                pd.Series({'statistic': 2.5}))

    def test_numpy_scalar(self):

        result = ru.statistic_to_series(np.float64(1.5))

        self.assertEqual(result['statistic'], 1.5)

    def test_dict(self):

        pdt.assert_series_equal(ru.statistic_to_series({'a': 1, 'b': 2}),
                                pd.Series({'a': 1.0, 'b': 2.0}))

    def test_series_passes_through(self):

        index = pd.MultiIndex.from_tuples([('RMSE', 'SWPC'), ('ME', 'SWPC')])
        series = pd.Series([1.0, 2.0], index=index)

        pdt.assert_series_equal(ru.statistic_to_series(series), series)

    def test_unsupported_type(self):

        with self.assertRaises(TypeError):
            ru.statistic_to_series([1, 2])


class TestBlockBootstrap(unittest.TestCase):

    def setUp(self):

        self.values = np.random.default_rng(1).normal(size=200)

    def test_scalar_statistic(self):

        samples = ru.block_bootstrap(self.values, np.mean, block_length=5,
                                     n_resamples=50, seed=0)

        self.assertEqual(samples.shape, (50, 1))
        self.assertEqual(list(samples.columns), ['statistic'])
        self.assertEqual(samples.index.name, 'resample')

    def test_dict_statistic(self):

        samples = ru.block_bootstrap(
            self.values, lambda x: {'mean': x.mean(), 'max': x.max()},
            block_length=5, n_resamples=20, seed=0)

        self.assertEqual(list(samples.columns), ['mean', 'max'])
        self.assertTrue(np.all(samples['max'] >= samples['mean']))

    def test_multiindex_series_statistic(self):

        def statistic(df):
            return pd.Series({('RMSE', 'a'): df['a'].pow(2).mean() ** 0.5,
                              ('RMSE', 'b'): df['b'].pow(2).mean() ** 0.5})

        df = pd.DataFrame({'a': self.values, 'b': 2 * self.values})
        samples = ru.block_bootstrap(df, statistic, block_length=5,
                                     n_resamples=10, seed=0)

        self.assertIsInstance(samples.columns, pd.MultiIndex)
        npt.assert_allclose(samples[('RMSE', 'b')], 2 * samples[('RMSE', 'a')])

    def test_resample_is_a_valid_block_resample(self):

        # Resample the row positions themselves to see the indices used
        positions = np.arange(30)
        captured = []

        def statistic(x):
            captured.append(x.copy())
            return 0.0

        ru.block_bootstrap(positions, statistic, block_length=4,
                           n_resamples=5, seed=0)

        for idx in captured:
            self.assertEqual(len(idx), 30)
            for start in range(0, 30, 4):
                block = idx[start:start + 4]
                npt.assert_array_equal(block,
                                       (block[0] + np.arange(len(block))) % 30)

    def test_paired_resampling(self):

        # Both datasets get the same rows, so their difference never varies
        data = {'swpc': self.values, 'baseline': self.values + 1.0}

        samples = ru.block_bootstrap(
            data, lambda d: np.mean(d['baseline'] - d['swpc']),
            block_length=7, n_resamples=30, seed=0)

        npt.assert_allclose(samples['statistic'], 1.0)

    def test_paired_resampling_dataframe_columns(self):

        df = pd.DataFrame({'swpc': self.values,
                           'baseline': self.values + 1.0})

        samples = ru.block_bootstrap(
            df, lambda d: (d['baseline'] - d['swpc']).mean(),
            block_length=7, n_resamples=30, seed=0)

        npt.assert_allclose(samples['statistic'], 1.0)

    def test_seed_reproducible(self):

        a = ru.block_bootstrap(self.values, np.mean, 5, 20, seed=3)
        b = ru.block_bootstrap(self.values, np.mean, 5, 20, seed=3)
        c = ru.block_bootstrap(self.values, np.mean, 5, 20, seed=4)

        pdt.assert_frame_equal(a, b)
        self.assertFalse(a.equals(c))

    def test_resamples_are_nested_in_n_resamples(self):

        short = ru.block_bootstrap(self.values, np.mean, 5, 20, seed=3)
        long = ru.block_bootstrap(self.values, np.mean, 5, 50, seed=3)

        pdt.assert_frame_equal(short, long.iloc[:20])

    def test_mean_is_unbiased(self):

        # The circular block bootstrap mean is unbiased for the sample mean
        samples = ru.block_bootstrap(self.values, np.mean, block_length=10,
                                     n_resamples=4000, seed=0)
        standard_error = samples['statistic'].std() / np.sqrt(4000)

        self.assertLess(abs(samples['statistic'].mean() - self.values.mean()),
                        4 * standard_error)

    def test_blocks_capture_autocorrelation(self):

        # For a strongly autocorrelated AR(1) series the iid bootstrap
        # (block_length=1) underestimates the standard error of the mean
        rng = np.random.default_rng(2)
        series = np.zeros(2000)
        for i in range(1, len(series)):
            series[i] = 0.9 * series[i - 1] + rng.normal()

        iid = ru.block_bootstrap(series, np.mean, 1, 500, seed=0)
        blocks = ru.block_bootstrap(series, np.mean, 50, 500, seed=0)

        self.assertGreater(blocks['statistic'].std(),
                           2 * iid['statistic'].std())

    def test_progress_bar_option(self):

        samples = ru.block_bootstrap(self.values, np.mean, 5, 3, seed=0,
                                     progress=True)

        self.assertEqual(len(samples), 3)

    def test_invalid_n_resamples(self):

        with self.assertRaises(ValueError):
            ru.block_bootstrap(self.values, np.mean, 5, 0)

    def test_invalid_block_length(self):

        with self.assertRaises(ValueError):
            ru.block_bootstrap(self.values, np.mean, 201, 5)


def ar1(phi, n, seed):
    """AR(1) series x_t = phi x_{t-1} + e_t with a 500-step burn-in."""

    rng = np.random.default_rng(seed)
    noise = rng.normal(size=n + 500)
    x = np.zeros_like(noise)
    for i in range(1, len(noise)):
        x[i] = phi * x[i - 1] + noise[i]

    return x[500:]


def ar1_cb_block_length(phi, n):
    """Politis-White optimal CB block length for an AR(1), from theory."""

    variance = 1 / (1 - phi ** 2)
    g0 = variance * (1 + phi) / (1 - phi)
    big_g = 2 * variance * phi / (1 - phi) ** 2

    return (2 * big_g ** 2 / (4 / 3 * g0 ** 2)) ** (1 / 3) * n ** (1 / 3)


class TestAutocovariance(unittest.TestCase):

    def test_known_values(self):

        # deviations from the mean 2.5: -1.5, -0.5, 0.5, 1.5
        x = np.array([1.0, 2.0, 3.0, 4.0])

        result = ru.autocovariance(x, 2)

        npt.assert_allclose(result, [5.0 / 4, 1.25 / 4, -1.5 / 4])

    def test_lag_zero_is_variance(self):

        x = np.random.default_rng(0).normal(size=100)

        self.assertAlmostEqual(ru.autocovariance(x, 0)[0], np.var(x))

    def test_nan_treated_as_missing(self):

        x = np.array([1.0, np.nan, 3.0, 4.0, 2.0])
        valid = x[~np.isnan(x)]
        deviation = np.array([1.0 - valid.mean(), 0.0, 3.0 - valid.mean(),
                              4.0 - valid.mean(), 2.0 - valid.mean()])

        result = ru.autocovariance(x, 1)

        npt.assert_allclose(result[0], np.var(valid))
        npt.assert_allclose(result[1], deviation[1:] @ deviation[:-1] / 4)

    def test_invalid_arguments(self):

        with self.assertRaises(ValueError):
            ru.autocovariance(np.arange(5.0), 5)
        with self.assertRaises(ValueError):
            ru.autocovariance(np.arange(5.0), -1)
        with self.assertRaises(ValueError):
            ru.autocovariance(np.array([1.0, np.nan, np.nan]), 1)


class TestAutocorrelation(unittest.TestCase):

    def test_lag_zero_is_one(self):

        acf = ru.autocorrelation(np.random.default_rng(0).normal(size=50), 5)

        self.assertEqual(acf[0], 1.0)

    def test_white_noise(self):

        acf = ru.autocorrelation(np.random.default_rng(0).normal(size=5000),
                                 10)

        self.assertTrue(np.all(np.abs(acf[1:]) < 4 / np.sqrt(5000)))

    def test_ar1_decays_geometrically(self):

        acf = ru.autocorrelation(ar1(0.7, 20000, seed=1), 3)

        npt.assert_allclose(acf, 0.7 ** np.arange(4), atol=0.03)

    def test_constant_series(self):

        with self.assertRaises(ValueError):
            ru.autocorrelation(np.ones(10), 2)


class TestDecorrelationLength(unittest.TestCase):

    def test_first_lag_below_threshold(self):

        acf = np.array([1.0, 0.8, 0.5, 0.3, 0.4, 0.1])

        self.assertEqual(ru.decorrelation_length(acf), 3)
        self.assertEqual(ru.decorrelation_length(acf, threshold=0.55), 2)

    def test_lag_zero_ignored(self):

        self.assertEqual(ru.decorrelation_length([1.0, 0.1], threshold=2.0),
                         1)

    def test_never_below(self):

        self.assertIsNone(ru.decorrelation_length([1.0, 0.9, 0.8]))

    def test_ar1(self):

        # 0.7^k first drops below 1/e at k = 3
        acf = ru.autocorrelation(ar1(0.7, 20000, seed=2), 10)

        self.assertEqual(ru.decorrelation_length(acf), 3)


class TestFlatTopWindow(unittest.TestCase):

    def test_values(self):

        npt.assert_allclose(
            ru.flat_top_window([0, 0.25, 0.5, -0.5, 0.75, 1.0, 1.5]),
            [1, 1, 1, 1, 0.5, 0, 0])


class TestPolitisWhiteBlockLength(unittest.TestCase):

    def test_white_noise_gives_one(self):

        x = np.random.default_rng(0).normal(size=5000)

        self.assertEqual(ru.politis_white_block_length(x), 1.0)

    def test_matches_ar1_theory(self):

        for phi in [0.3, 0.5, 0.8]:
            estimates = [ru.politis_white_block_length(ar1(phi, 20000, seed))
                         for seed in range(5)]
            npt.assert_allclose(np.median(estimates),
                                ar1_cb_block_length(phi, 20000), rtol=0.15)

    def test_increases_with_persistence(self):

        lengths = [ru.politis_white_block_length(ar1(phi, 5000, seed=3))
                   for phi in [0.2, 0.5, 0.8]]

        self.assertTrue(lengths[0] < lengths[1] < lengths[2])

    def test_capped_at_maximum(self):

        # Differenced white noise has a long-run variance near zero, which
        # sends the estimate past the cap min(3 sqrt(n), n/3)
        x = np.diff(np.random.default_rng(0).normal(size=401))

        self.assertEqual(ru.politis_white_block_length(x), 3 * np.sqrt(400))

    def test_handles_nan(self):

        x = ar1(0.5, 5000, seed=5)
        x_missing = x.copy()
        x_missing[::97] = np.nan

        npt.assert_allclose(ru.politis_white_block_length(x_missing),
                            ru.politis_white_block_length(x), rtol=0.15)

    def test_too_short(self):

        with self.assertRaises(ValueError):
            ru.politis_white_block_length(np.arange(10.0))

    def test_constant_series(self):

        with self.assertRaises(ValueError):
            ru.politis_white_block_length(np.ones(500))


def fractional_noise(d, n, seed):
    # ARFIMA(0, d, 0) by its MA(infinity) weights, truncated at n + 2000 terms
    n_weights = n + 2000
    weights = np.ones(n_weights)
    for k in range(1, n_weights):
        weights[k] = weights[k - 1] * (k - 1 + d) / k
    noise = np.random.default_rng(seed).normal(size=n_weights + n)
    return np.convolve(noise, weights)[n_weights - 1:n_weights - 1 + n]


class TestAsColumns(unittest.TestCase):

    def test_shapes(self):

        self.assertEqual(ru.as_columns(np.arange(5)).shape, (5, 1))
        self.assertEqual(ru.as_columns(np.ones((5, 3))).shape, (5, 3))

    def test_invalid(self):

        with self.assertRaises(ValueError):
            ru.as_columns(np.ones((2, 2, 2)))
        with self.assertRaises(ValueError):
            ru.as_columns(np.array([1.0, np.nan]))
        with self.assertRaises(ValueError):
            ru.as_columns(np.array([1.0, np.inf]))


class TestCircularBlockStandardError(unittest.TestCase):

    def test_iid_case(self):

        x = np.random.default_rng(0).normal(size=50)
        x -= x.mean()

        npt.assert_allclose(ru.circular_block_standard_error(x, 1),
                            [np.sqrt(50 * np.mean(x ** 2))])

    def test_one_block_is_zero(self):

        x = np.random.default_rng(1).normal(size=30)
        x -= x.mean()

        npt.assert_allclose(ru.circular_block_standard_error(x, 30), [0],
                            atol=1e-12)

    def test_matches_bootstrap(self):

        x = ar1(0.6, 120, seed=2)
        x -= x.mean()
        block_length = 6
        sums = ru.circular_block_totals(x[:, None], block_length, 40000,
                                        seed=3)[:, 0]

        result = ru.circular_block_standard_error(x, block_length)[0]

        self.assertAlmostEqual(result / sums.std(), 1, delta=0.02)

    def test_uncentred_input_is_centred(self):

        x = ar1(0.6, 120, seed=5)
        centred = x - x.mean()

        for block_length in [1, 6, 7, 120]:
            npt.assert_allclose(
                ru.circular_block_standard_error(x + 3, block_length),
                ru.circular_block_standard_error(centred, block_length),
                atol=1e-12)

    def test_uncentred_matches_bootstrap(self):

        # The bootstrap SE of the sum doesn't depend on the mean
        x = ar1(0.6, 120, seed=6) + 3
        block_length = 6
        sums = ru.circular_block_totals(x[:, None], block_length, 40000,
                                        seed=7)[:, 0]

        result = ru.circular_block_standard_error(x, block_length)[0]

        self.assertAlmostEqual(result / sums.std(), 1, delta=0.02)

    def test_columns_independent(self):

        x = np.random.default_rng(4).normal(size=(40, 3))

        result = ru.circular_block_standard_error(x, 4)

        for k in range(3):
            npt.assert_allclose(
                result[k], ru.circular_block_standard_error(x[:, k], 4)[0])

    def test_invalid_block_length(self):

        with self.assertRaises(ValueError):
            ru.circular_block_standard_error(np.ones(5), 0)
        with self.assertRaises(ValueError):
            ru.circular_block_standard_error(np.ones(5), 6)


class TestBlockMeanVariance(unittest.TestCase):

    def test_known_values(self):

        # block means of length 2: 1.5, 2.5, 3.5
        result = ru.block_mean_variance([1.0, 2.0, 3.0, 4.0], [1, 2])

        npt.assert_allclose(result[:, 0], [1.25, 2 / 3])

    def test_white_noise_falls_as_one_over_l(self):

        x = np.random.default_rng(5).normal(size=20000)

        result = ru.block_mean_variance(x, [1, 10])[:, 0]

        self.assertAlmostEqual(result[1] / result[0], 0.1, delta=0.01)

    def test_columns(self):

        x = np.random.default_rng(6).normal(size=(30, 2))

        result = ru.block_mean_variance(x, [3])

        self.assertEqual(result.shape, (1, 2))
        npt.assert_allclose(result[0, 1],
                            ru.block_mean_variance(x[:, 1], [3])[0, 0])

    def test_invalid_block_length(self):

        with self.assertRaises(ValueError):
            ru.block_mean_variance(np.ones(5), [0])
        with self.assertRaises(ValueError):
            ru.block_mean_variance(np.ones(5), [6])


class TestLocalWhittle(unittest.TestCase):

    def test_white_noise(self):

        x = np.random.default_rng(7).normal(size=4096)

        d, se = ru.local_whittle(x, 200)

        self.assertLess(abs(d[0]), 3 * se)

    def test_fractional_noise(self):

        for d_true in [0.15, 0.3]:
            x = fractional_noise(d_true, 4096, seed=8)

            d, se = ru.local_whittle(x, 200)

            self.assertLess(abs(d[0] - d_true), 3 * se)

    def test_standard_error(self):

        x = np.random.default_rng(9).normal(size=1000)

        self.assertAlmostEqual(ru.local_whittle(x, 100)[1], 1 / 20)
        self.assertAlmostEqual(ru.local_whittle(x, 100, 37)[1], 1 / 16)

    def test_scale_and_columns(self):

        x = fractional_noise(0.2, 1000, seed=10)
        both = np.column_stack([x, 5 * x + 3])

        d, _ = ru.local_whittle(both, 60)

        self.assertEqual(d[0], d[1])
        self.assertEqual(d[0], ru.local_whittle(x, 60)[0][0])

    def test_invalid_arguments(self):

        x = np.ones(20)
        with self.assertRaises(ValueError):
            ru.local_whittle(x, 0)
        with self.assertRaises(ValueError):
            ru.local_whittle(x, 11)
        with self.assertRaises(ValueError):
            ru.local_whittle(x, 5, 6)
        with self.assertRaises(ValueError):
            ru.local_whittle(x, 5, 0)


class TestPercentileInterval(unittest.TestCase):

    def test_known_quantiles(self):

        samples = pd.DataFrame({'a': np.arange(101.0),
                                'b': np.arange(101.0) * 2})

        interval = ru.percentile_interval(samples, confidence=0.9)

        self.assertEqual(list(interval.columns), ['lower', 'upper'])
        npt.assert_allclose(interval.loc['a'], [5.0, 95.0])
        npt.assert_allclose(interval.loc['b'], [10.0, 190.0])

    def test_series_input(self):

        interval = ru.percentile_interval(
            pd.Series(np.arange(101.0), name='a'), confidence=0.95)

        npt.assert_allclose(interval.loc['a'], [2.5, 97.5])

    def test_nan_ignored(self):

        values = np.append(np.arange(101.0), [np.nan] * 20)

        interval = ru.percentile_interval(pd.DataFrame({'a': values}), 0.9)

        npt.assert_allclose(interval.loc['a'], [5.0, 95.0])

    def test_inf_ignored(self):

        values = np.append(np.arange(101.0), [np.inf] * 5 + [-np.inf] * 5)

        interval = ru.percentile_interval(pd.DataFrame({'a': values}), 0.9)

        npt.assert_allclose(interval.loc['a'], [5.0, 95.0])

    def test_invalid_confidence(self):

        with self.assertRaises(ValueError):
            ru.percentile_interval(pd.DataFrame({'a': [1.0]}), 1.0)
        with self.assertRaises(ValueError):
            ru.percentile_interval(pd.DataFrame({'a': [1.0]}), 0.0)


class TestDegenerateStatistics(unittest.TestCase):

    def test_flags(self):

        samples = pd.DataFrame({
            'fine': np.arange(200.0),
            'constant': np.ones(200),
            'constant where defined': np.append(np.ones(150), [np.nan] * 50),
            'rarely undefined': np.append(np.arange(199.0), np.nan),
            'often undefined': np.append(np.arange(180.0), [np.inf] * 20),
            'never defined': np.full(200, np.nan)})

        flags = ru.degenerate_statistics(samples, max_invalid_fraction=0.01)

        self.assertEqual(flags.loc['fine', 'flag'], '')
        self.assertEqual(flags.loc['constant', 'flag'], 'zero SE')
        self.assertEqual(flags.loc['constant where defined', 'flag'],
                         'zero SE; undefined in 25.0% of resamples')
        self.assertEqual(flags.loc['rarely undefined', 'flag'], '')
        self.assertAlmostEqual(
            flags.loc['rarely undefined', 'invalid fraction'], 0.005)
        self.assertEqual(flags.loc['often undefined', 'flag'],
                         'undefined in 10.0% of resamples')
        self.assertEqual(flags.loc['never defined', 'flag'],
                         'undefined in 100.0% of resamples')

    def test_threshold(self):

        samples = pd.DataFrame({'a': np.append(np.arange(95.0),
                                               [np.nan] * 5)})

        self.assertEqual(
            ru.degenerate_statistics(samples, 0.1).loc['a', 'flag'], '')
        self.assertEqual(
            ru.degenerate_statistics(samples, 0.01).loc['a', 'flag'],
            'undefined in 5.0% of resamples')

    def test_large_values_not_flagged_as_constant(self):

        samples = pd.DataFrame({'a': 1e6 + np.arange(10.0)})

        flags = ru.degenerate_statistics(samples)

        self.assertFalse(flags.loc['a', 'zero SE'])


class TestBootstrapSummary(unittest.TestCase):

    def setUp(self):

        self.samples = pd.DataFrame({'a': np.arange(101.0),
                                     'b': np.append(np.arange(91.0),
                                                    [np.nan] * 10)})

    def test_columns_and_values(self):

        summary = ru.bootstrap_summary(self.samples, confidence=0.9)

        self.assertEqual(list(summary.columns),
                         ['mean', 'std', 'lower', 'upper', 'n_valid', 'flag'])
        self.assertEqual(summary.loc['a', 'mean'], 50.0)
        npt.assert_allclose(summary.loc['a', 'std'],
                            np.std(np.arange(101.0), ddof=1))
        npt.assert_allclose(
            summary.loc['a', ['lower', 'upper']].astype(float), [5, 95])
        self.assertEqual(summary.loc['a', 'n_valid'], 101)
        self.assertEqual(summary.loc['b', 'n_valid'], 91)
        self.assertEqual(summary.loc['a', 'flag'], '')
        self.assertEqual(summary.loc['b', 'flag'],
                         'undefined in 9.9% of resamples')

    def test_inf_treated_as_undefined(self):

        values = np.append(np.arange(101.0), [np.inf] * 10)

        summary = ru.bootstrap_summary(pd.DataFrame({'a': values}),
                                       confidence=0.9)

        self.assertEqual(summary.loc['a', 'mean'], 50.0)
        npt.assert_allclose(summary.loc['a', 'std'],
                            np.std(np.arange(101.0), ddof=1))
        npt.assert_allclose(
            summary.loc['a', ['lower', 'upper']].astype(float), [5, 95])
        self.assertEqual(summary.loc['a', 'n_valid'], 101)
        self.assertIn('undefined', summary.loc['a', 'flag'])

    def test_zero_se_flagged(self):

        samples = pd.DataFrame({'constant': np.zeros(50),
                                'varies': np.arange(50.0)})

        summary = ru.bootstrap_summary(samples)

        self.assertEqual(summary.loc['constant', 'flag'], 'zero SE')
        self.assertEqual(summary.loc['varies', 'flag'], '')

    def test_estimate_dict(self):

        summary = ru.bootstrap_summary(self.samples, {'a': 49.0, 'b': 44.0})

        self.assertEqual(summary.columns[0], 'estimate')
        npt.assert_allclose(summary['estimate'], [49.0, 44.0])

    def test_estimate_scalar(self):

        samples = ru.block_bootstrap(np.arange(50.0), np.mean, 5, 20, seed=0)

        summary = ru.bootstrap_summary(samples, estimate=24.5)

        self.assertEqual(summary.loc['statistic', 'estimate'], 24.5)

    def test_estimate_multiindex(self):

        index = pd.MultiIndex.from_tuples([('RMSE', 'swpc'),
                                           ('RMSE', 'persistence')])
        samples = pd.DataFrame([[1.0, 2.0], [1.2, 2.2]], columns=index)
        estimate = pd.Series([1.1, 2.1], index=index)

        summary = ru.bootstrap_summary(samples, estimate)

        npt.assert_allclose(summary['estimate'], [1.1, 2.1])
        self.assertIsInstance(summary.index, pd.MultiIndex)


if __name__ == '__main__':
    unittest.main()
