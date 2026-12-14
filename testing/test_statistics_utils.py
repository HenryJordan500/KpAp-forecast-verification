import math
import unittest

import numpy as np
import numpy.testing as npt
import pandas as pd
import pandas.testing as pdt

import src.resample_utils as ru
import src.statistics_utils as su

KP_THIRDS = np.round(np.arange(28) / 3, 3)  # 0, 0.333, ..., 9


def random_dataset(n_days, seed, nan_fraction=0.0):
    """
    Paired dataset of Kp-like values in thirds, with events at every G-level.

    Observations have 3 decimals (as GFZ) and SWPC 2 decimals (as the SWPC
    sheet), so the threshold tolerance is exercised. A fraction of slots of
    every array is set to NaN, plus one whole missing SWPC day.
    """

    rng = np.random.default_rng(seed)
    obs = rng.choice(KP_THIRDS, size=(n_days, 24))
    data = {'obs': obs}
    for name, decimals in [('SWPC', 2), ('persistence', 3),
                           ('recurrence', 3)]:
        noisy = obs + rng.choice([-1, -1/3, 0, 0, 1/3, 1], size=obs.shape)
        data[name] = np.round(np.clip(noisy, 0, 9), decimals)
    for key in data:
        data[key] = data[key].copy()
        data[key][rng.random(obs.shape) < nan_fraction] = np.nan
    if nan_fraction:
        data['SWPC'][n_days // 2] = np.nan
    return data


def divide(x, y):
    """x / y with numpy's conventions for division by 0."""

    if y == 0:
        return math.nan if x == 0 else math.copysign(math.inf, x)
    return x / y


def reference_statistics(data):
    """
    Independent, loop-based version of su.verification_statistics.

    HSS uses the equivalent form (a + d - E) / (N - E), with
    E = [(a + b)(a + c) + (c + d)(b + d)] / N the number correct by chance.
    """

    out = {}
    for bucket, cols in su.BUCKETS.items():
        slots = []
        for i in range(len(data['obs'])):
            for j in range(cols.start, cols.stop):
                values = {k: float(v[i, j]) for k, v in data.items()}
                if all(math.isfinite(v) for v in values.values()):
                    slots.append(values)
        obs = [s['obs'] for s in slots]
        n = len(obs)
        mean_obs = sum(obs) / n
        var_obs = sum((o - mean_obs) ** 2 for o in obs) / n

        metrics = {}
        for name in su.FORECASTS:
            errors = [s[name] - s['obs'] for s in slots]
            mse = sum(e * e for e in errors) / n
            m = {'RMSE': math.sqrt(mse), 'MAE': sum(map(abs, errors)) / n,
                 'ME': sum(errors) / n, 'PE': 1 - mse / var_obs,
                 'MSE': mse}
            m['|ME|'] = abs(m['ME'])
            for level, threshold in su.THRESHOLDS.items():
                a = b = c = d = 0
                for s in slots:
                    forecast = s[name] >= threshold - 0.01
                    observed = s['obs'] >= threshold - 0.01
                    a += forecast and observed
                    b += forecast and not observed
                    c += observed and not forecast
                    d += not forecast and not observed
                chance = ((a + b) * (a + c) + (c + d) * (b + d)) / n
                m[f'HSS {level}'] = divide(a + d - chance, n - chance)
                m[f'POD {level}'] = divide(a, a + c)
                m[f'POFD {level}'] = divide(b, b + d)
                m[f'TSS {level}'] = m[f'POD {level}'] - m[f'POFD {level}']
                m[f'FAR {level}'] = divide(b, a + b)
                m[f'FB {level}'] = divide(a + b, a + c)
            metrics[name] = m

        for name in su.FORECASTS:
            for metric in su.REPORTED:
                out[(bucket, metric, name)] = metrics[name][metric]
        for base in su.BASELINES:
            out[(bucket, 'SS', f'SWPC vs {base}')] = (
                1 - metrics['SWPC']['MSE'] / metrics[base]['MSE'])
            for metric in su.DIFFERENCED:
                out[(bucket, f'Δ{metric}', f'SWPC − {base}')] = (
                    metrics['SWPC'][metric] - metrics[base][metric])
    return pd.Series(out)


def assert_same_statistics(test_case, expected, result, rtol=1e-9):
    """Same index, values to rtol, NaN and ±inf in the same places."""

    test_case.assertEqual(set(result.index), set(expected.index))
    npt.assert_allclose(result.reindex(expected.index).to_numpy(float),
                        expected.to_numpy(float), rtol=rtol, atol=1e-12,
                        equal_nan=True)


class TestExceeds(unittest.TestCase):

    def test_both_precisions_of_thirds(self):

        # GFZ stores 5- as 4.667, the SWPC sheet as 4.67
        values = np.array([4.333, 4.33, 4.667, 4.67, 5.0, 6.333, 6.667])

        npt.assert_array_equal(su.exceeds(values, su.THRESHOLDS['G1']),
                               [False, False, True, True, True, True, True])
        npt.assert_array_equal(su.exceeds(values, su.THRESHOLDS['G3']),
                               [False] * 6 + [True])

    def test_nan_is_not_an_event(self):

        self.assertFalse(su.exceeds(np.array([np.nan]), 0)[0])


class TestBinaryScores(unittest.TestCase):

    def events(self, a, b, c, d):
        # Event arrays with a hits, b false alarms, c misses, d correct nos
        forecast = np.array([1] * a + [1] * b + [0] * c + [0] * d, bool)
        observed = np.array([1] * a + [0] * b + [1] * c + [0] * d, bool)
        return forecast, observed

    def test_known_table(self):

        scores = su.binary_scores(*self.events(a=3, b=2, c=1, d=4))

        self.assertAlmostEqual(scores['POD'], 3 / 4)
        self.assertAlmostEqual(scores['POFD'], 2 / 6)
        self.assertAlmostEqual(scores['FAR'], 2 / 5)
        self.assertAlmostEqual(scores['FB'], 5 / 4)
        # 2(ad - bc) / [(a + c)(c + d) + (a + b)(b + d)] = 20 / 50
        self.assertAlmostEqual(scores['HSS'], 0.4)
        # POD - POFD = 3/4 - 2/6
        self.assertAlmostEqual(scores['TSS'], 5 / 12)

    def test_tss_matches_determinant_form(self):

        # TSS = (ad - bc) / [(a + c)(b + d)]
        rng = np.random.default_rng(1)
        for _ in range(50):
            a, b, c, d = rng.integers(1, 30, size=4)
            scores = su.binary_scores(*self.events(a, b, c, d))
            self.assertAlmostEqual(scores['TSS'],
                                   (a * d - b * c) / ((a + c) * (b + d)))

    def test_hss_equals_tss_when_unbiased(self):

        # FB = 1 (b = c) makes the two denominators equal
        for a, b, d in [(3, 2, 10), (1, 7, 40), (12, 5, 5)]:
            scores = su.binary_scores(*self.events(a, b, b, d))
            self.assertAlmostEqual(scores['FB'], 1)
            self.assertAlmostEqual(scores['HSS'], scores['TSS'])

    def test_tss_not_hss_rewards_overforecasting_rare_events(self):

        # Doubling the forecasts of a rare event: 2 more hits, 18 more
        # false alarms. POFD barely moves, so TSS rises; HSS falls.
        cautious = su.binary_scores(*self.events(a=2, b=2, c=8, d=988))
        eager = su.binary_scores(*self.events(a=4, b=20, c=6, d=970))

        self.assertGreater(eager['TSS'], cautious['TSS'])
        self.assertLess(eager['HSS'], cautious['HSS'])

    def test_hss_matches_chance_corrected_form(self):

        rng = np.random.default_rng(0)
        for _ in range(50):
            a, b, c, d = rng.integers(0, 30, size=4)
            n = a + b + c + d
            chance = ((a + b) * (a + c) + (c + d) * (b + d)) / n
            if n == chance:
                continue
            scores = su.binary_scores(*self.events(a, b, c, d))
            self.assertAlmostEqual(scores['HSS'],
                                   (a + d - chance) / (n - chance))

    def test_perfect_forecast(self):

        scores = su.binary_scores(*self.events(a=5, b=0, c=0, d=20))

        self.assertEqual(scores, {'HSS': 1.0, 'TSS': 1.0, 'POD': 1.0,
                                  'POFD': 0.0, 'FAR': 0.0, 'FB': 1.0})

    def test_never_forecast(self):

        scores = su.binary_scores(*self.events(a=0, b=0, c=5, d=20))

        self.assertEqual(scores['HSS'], 0)
        self.assertEqual(scores['TSS'], 0)
        self.assertEqual(scores['POD'], 0)
        self.assertEqual(scores['FB'], 0)
        self.assertTrue(np.isnan(scores['FAR']))  # 0 / 0

    def test_always_forecast(self):

        scores = su.binary_scores(*self.events(a=5, b=20, c=0, d=0))

        self.assertEqual(scores['HSS'], 0)
        self.assertEqual(scores['TSS'], 0)

    def test_no_observed_events(self):

        scores = su.binary_scores(*self.events(a=0, b=3, c=0, d=20))

        self.assertTrue(np.isnan(scores['POD']))
        self.assertTrue(np.isnan(scores['TSS']))
        self.assertEqual(scores['FB'], np.inf)
        self.assertEqual(scores['FAR'], 1)
        self.assertEqual(scores['HSS'], 0)

    def test_no_events_at_all(self):

        scores = su.binary_scores(*self.events(a=0, b=0, c=0, d=20))

        for score in ['HSS', 'TSS', 'POD', 'FAR', 'FB']:
            self.assertTrue(np.isnan(scores[score]), score)
        self.assertEqual(scores['POFD'], 0)

    def test_empty_input(self):

        scores = su.binary_scores(np.array([], bool), np.array([], bool))

        self.assertTrue(all(np.isnan(v) for v in scores.values()))


class TestForecastMetrics(unittest.TestCase):

    def test_known_values(self):

        observed = np.array([1.0, 2.0, 5.0, 7.0])
        forecast = np.array([2.0, 2.0, 4.0, 7.0])
        events = {level: su.exceeds(observed, t)
                  for level, t in su.THRESHOLDS.items()}

        m = su.forecast_metrics(forecast, observed, events)

        # Errors 1, 0, -1, 0; Var(obs) = 5.6875 (population variance)
        self.assertAlmostEqual(m['MSE'], 0.5)
        self.assertAlmostEqual(m['RMSE'], np.sqrt(0.5))
        self.assertAlmostEqual(m['MAE'], 0.5)
        self.assertAlmostEqual(m['ME'], 0)
        self.assertAlmostEqual(m['|ME|'], 0)
        self.assertAlmostEqual(m['PE'], 1 - 0.5 / 5.6875)
        # G1: observed at 5 and 7, forecast only at 7
        self.assertAlmostEqual(m['POD G1'], 0.5)
        self.assertAlmostEqual(m['FAR G1'], 0)
        # G3: observed and forecast at 7 only
        self.assertAlmostEqual(m['HSS G3'], 1)
        self.assertAlmostEqual(m['TSS G3'], 1)
        # G1: POD 1/2, POFD 0
        self.assertAlmostEqual(m['TSS G1'], 0.5)

    def test_negative_bias(self):

        observed = np.array([3.0, 4.0])
        events = {level: su.exceeds(observed, t)
                  for level, t in su.THRESHOLDS.items()}

        m = su.forecast_metrics(observed - 0.5, observed, events)

        self.assertAlmostEqual(m['ME'], -0.5)
        self.assertAlmostEqual(m['|ME|'], 0.5)

    def test_has_every_reported_and_differenced_metric(self):

        observed = np.array([1.0, 6.0, 8.0])
        events = {level: su.exceeds(observed, t)
                  for level, t in su.THRESHOLDS.items()}

        m = su.forecast_metrics(observed, observed, events)

        self.assertTrue(set(su.REPORTED) <= set(m))
        self.assertTrue(set(su.DIFFERENCED) <= set(m))
        self.assertIn('MSE', m)


class TestValidSlots(unittest.TestCase):

    def test_nan_in_any_array_drops_slot(self):

        data = random_dataset(4, seed=0)
        data['obs'][0, 0] = np.nan
        data['persistence'][1, 3] = np.nan
        data['recurrence'][2, 23] = np.inf

        valid = su.valid_slots(data, slice(0, 24))

        self.assertEqual(valid.sum(), 4 * 24 - 3)
        self.assertFalse(valid[0, 0] or valid[1, 3] or valid[2, 23])

    def test_bucket_columns_only(self):

        data = random_dataset(4, seed=0)
        data['SWPC'][0, 10] = np.nan

        self.assertTrue(su.valid_slots(data, su.BUCKETS['day 1']).all())
        self.assertEqual(su.valid_slots(data, su.BUCKETS['day 2']).sum(),
                         4 * 8 - 1)


class TestVerificationStatistics(unittest.TestCase):

    def setUp(self):

        self.data = random_dataset(60, seed=1, nan_fraction=0.03)

    def test_index(self):

        result = su.verification_statistics(self.data)

        self.assertEqual(result.index.names, ['bucket', 'metric', 'forecast'])
        self.assertTrue(result.index.is_unique)
        # Per bucket: 3 forecasts x 22 reported, 2 baselines x (SS + 22 Δ)
        self.assertEqual(len(result), 4 * (3 * 22 + 2 * 23))
        self.assertEqual(len(result), 448)

    def test_matches_reference(self):

        assert_same_statistics(self, reference_statistics(self.data),
                               su.verification_statistics(self.data))

    def test_matches_reference_without_nans(self):

        data = random_dataset(40, seed=2)

        assert_same_statistics(self, reference_statistics(data),
                               su.verification_statistics(data))

    def test_every_g_level_has_events(self):

        # Guards the other tests: the random data exercise every score
        result = su.verification_statistics(self.data)

        self.assertTrue(np.isfinite(result.to_numpy(float)).all())

    def test_nan_slot_dropped_from_every_forecast(self):

        # Removing a slot from one forecast changes the others' statistics
        # exactly as removing it from all arrays does
        data = random_dataset(30, seed=3)
        one = {k: v.copy() for k, v in data.items()}
        one['recurrence'][5, 2] = np.nan
        every = {k: v.copy() for k, v in data.items()}
        for v in every.values():
            v[5, 2] = np.nan

        pdt.assert_series_equal(su.verification_statistics(one),
                                su.verification_statistics(every))
        self.assertNotEqual(
            su.verification_statistics(one)[('day 1', 'RMSE', 'SWPC')],
            su.verification_statistics(data)[('day 1', 'RMSE', 'SWPC')])

    def test_buckets_use_their_own_leads(self):

        changed = {k: v.copy() for k, v in self.data.items()}
        changed['SWPC'][:, 8:] = 9.0

        before = su.verification_statistics(self.data)
        after = su.verification_statistics(changed)

        pdt.assert_series_equal(before['day 1'], after['day 1'])
        for bucket in ['day 2', 'day 3', 'all']:
            self.assertNotEqual(before[(bucket, 'ME', 'SWPC')],
                                after[(bucket, 'ME', 'SWPC')])

    def test_all_bucket_pools_day_buckets(self):

        result = su.verification_statistics(self.data)
        valid = {b: su.valid_slots(self.data, c).sum()
                 for b, c in su.BUCKETS.items()}

        pooled = sum(valid[b] * result[(b, 'ME', 'SWPC')]
                     for b in ['day 1', 'day 2', 'day 3']) / valid['all']

        self.assertAlmostEqual(result[('all', 'ME', 'SWPC')], pooled)

    def test_comparisons(self):

        result = su.verification_statistics(self.data)

        for bucket in su.BUCKETS:
            r = result[bucket]
            for base in su.BASELINES:
                # SS = 1 - MSE_SWPC / MSE_base = 1 - (1 - PE_SWPC) / (1 - PE)
                self.assertAlmostEqual(
                    r[('SS', f'SWPC vs {base}')],
                    1 - (1 - r[('PE', 'SWPC')]) / (1 - r[('PE', base)]))
                self.assertAlmostEqual(
                    r[('SS', f'SWPC vs {base}')],
                    1 - r[('RMSE', 'SWPC')] ** 2 / r[('RMSE', base)] ** 2)
                self.assertAlmostEqual(
                    r[('Δ|ME|', f'SWPC − {base}')],
                    abs(r[('ME', 'SWPC')]) - abs(r[('ME', base)]))
                for metric in ['RMSE', 'HSS G2', 'TSS G1', 'FB G3']:
                    self.assertAlmostEqual(
                        r[(f'Δ{metric}', f'SWPC − {base}')],
                        r[(metric, 'SWPC')] - r[(metric, base)])

    def test_perfect_swpc(self):

        data = random_dataset(20, seed=4)
        data['SWPC'] = data['obs'].copy()

        r = su.verification_statistics(data)['all']

        self.assertEqual(r[('RMSE', 'SWPC')], 0)
        self.assertEqual(r[('PE', 'SWPC')], 1)
        for base in su.BASELINES:
            self.assertEqual(r[('SS', f'SWPC vs {base}')], 1)
        for level in su.THRESHOLDS:
            self.assertEqual(r[(f'HSS {level}', 'SWPC')], 1)
            self.assertEqual(r[(f'TSS {level}', 'SWPC')], 1)

    def test_undefined_scores_without_g3(self):

        data = random_dataset(20, seed=5)
        for key in data:
            data[key] = np.minimum(data[key], 5.0)

        r = su.verification_statistics(data)

        self.assertTrue(np.isnan(r[('all', 'POD G3', 'SWPC')]))
        self.assertTrue(np.isnan(r[('all', 'HSS G3', 'SWPC')]))
        self.assertTrue(np.isnan(r[('all', 'TSS G3', 'SWPC')]))
        self.assertEqual(r[('all', 'POFD G3', 'SWPC')], 0)


class TestDayTotals(unittest.TestCase):

    def test_shape_and_finite(self):

        data = random_dataset(30, seed=6, nan_fraction=0.05)

        totals = su.day_totals(data)

        self.assertEqual(totals.shape, (30, len(su.TOTAL_COLUMNS)))
        self.assertTrue(np.isfinite(totals).all())

    def test_known_day(self):

        data = {k: np.full((1, 24), np.nan) for k in ['obs'] + su.FORECASTS}
        data['obs'][0, :3] = [4.667, 7.0, 2.0]
        data['SWPC'][0, :3] = [5.0, 6.67, 2.0]
        data['persistence'][0, :3] = [1.0, 1.0, 1.0]
        data['recurrence'][0, :3] = [7.0, 7.0, 7.0]

        totals = pd.Series(su.day_totals(data)[0], index=su.TOTAL_COLUMNS)
        day1 = totals['day 1']

        self.assertEqual(day1[('obs', 'n')], 3)
        self.assertAlmostEqual(day1[('obs', 'sum')], 13.667)
        self.assertAlmostEqual(day1[('obs', 'sum sq')],
                               4.667 ** 2 + 49 + 4)
        self.assertEqual(day1[('obs', 'events G1')], 2)
        self.assertEqual(day1[('obs', 'events G3')], 1)
        self.assertAlmostEqual(day1[('SWPC', 'sum e')], 0.333 - 0.33)
        self.assertEqual(day1[('SWPC', 'hits G1')], 2)
        self.assertEqual(day1[('SWPC', 'hits G3')], 1)
        self.assertEqual(day1[('persistence', 'events G1')], 0)
        self.assertEqual(day1[('recurrence', 'events G3')], 3)
        self.assertEqual(day1[('recurrence', 'hits G3')], 1)
        self.assertEqual(totals[('day 2', 'obs', 'n')], 0)

    def test_dropped_slots_contribute_zero(self):

        data = random_dataset(10, seed=7)
        data['persistence'][3] = np.nan

        totals = su.day_totals(data)

        npt.assert_array_equal(totals[3], 0)


class TestStatisticsFromTotals(unittest.TestCase):

    def setUp(self):

        self.data = random_dataset(60, seed=8, nan_fraction=0.03)
        self.totals = su.day_totals(self.data)

    def test_columns_match_verification_statistics(self):

        result = su.statistics_from_totals(self.totals.sum(axis=0))

        self.assertEqual(result.columns.names,
                         ['bucket', 'metric', 'forecast'])
        self.assertEqual(list(result.columns),
                         list(su.verification_statistics(self.data).index))

    def test_matches_verification_statistics(self):

        result = su.statistics_from_totals(self.totals.sum(axis=0)).iloc[0]

        assert_same_statistics(self, su.verification_statistics(self.data),
                               result)

    def test_matches_on_resamples(self):

        # Totals of a resample = sum of the per-day totals of its days
        rng = np.random.default_rng(9)
        for block_length in [1, 7, 60]:
            idx = ru.circular_block_indices(60, block_length, rng)
            expected = su.verification_statistics(ru.take_rows(self.data,
                                                               idx))
            result = su.statistics_from_totals(
                self.totals[idx].sum(axis=0)).iloc[0]
            assert_same_statistics(self, expected, result)

    def test_undefined_scores_in_same_places(self):

        data = random_dataset(20, seed=10)
        for key in data:
            data[key] = np.minimum(data[key], 5.0)

        expected = su.verification_statistics(data)
        result = su.statistics_from_totals(
            su.day_totals(data).sum(axis=0)).iloc[0]

        self.assertTrue(np.isnan(expected.to_numpy(float)).any())
        assert_same_statistics(self, expected, result)

    def test_batch_rows_are_independent(self):

        rng = np.random.default_rng(11)
        batch = np.stack([self.totals[rng.integers(0, 60, 60)].sum(axis=0)
                          for _ in range(5)])

        result = su.statistics_from_totals(batch)

        self.assertEqual(result.shape, (5, 448))
        for i in range(5):
            pdt.assert_frame_equal(
                result.iloc[[i]].reset_index(drop=True),
                su.statistics_from_totals(batch[i]))


class TestFastBootstrap(unittest.TestCase):

    def test_matches_block_bootstrap(self):

        # Same seed -> same resamples as the direct method, across chunks
        data = random_dataset(45, seed=12, nan_fraction=0.03)
        totals = su.day_totals(data)
        for block_length in [1, 7, 45]:
            expected = ru.block_bootstrap(data, su.verification_statistics,
                                          block_length, 25, seed=13)
            result = su.fast_bootstrap(totals, block_length, 25, seed=13,
                                       chunk_size=10)
            self.assertEqual(result.index.name, 'resample')
            npt.assert_allclose(result[expected.columns].to_numpy(float),
                                expected.to_numpy(float), rtol=1e-9,
                                atol=1e-12, equal_nan=True)

    def test_full_length_block_returns_estimate(self):

        # l = n: every resample is a rotation of the data
        data = random_dataset(30, seed=14)
        totals = su.day_totals(data)

        result = su.fast_bootstrap(totals, 30, 5, seed=15)

        estimate = su.verification_statistics(data)
        for i in range(5):
            assert_same_statistics(self, estimate, result.iloc[i])


if __name__ == '__main__':
    unittest.main()
