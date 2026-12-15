import pandas as pd
import numpy as np
from pathlib import Path

import pandas.testing as pdt
import numpy.testing as npt
import unittest
from unittest import mock
import tempfile

import src.get_raw_kp_ap_utils as get_raw_kp_ap_utils


class TestKpApExtraction(unittest.TestCase):

    # Function to find missing dates in list of datetimes
    def test_datetime_conversion(self):

        years = [1999, 2000, 1998]
        months = [1, 2, 3]
        days = [11, 14, 15]
        hours = [00.0, 10.0, 01.0]
        other = [2, 1, 0]

        full_test_data_hr = pd.DataFrame({'#YYY': years,
                                          'MM': months,
                                          'DD': days,
                                          'hh.h': hours,
                                          'other': other})

        full_test_data_nohr = pd.DataFrame({'#YYY': years,
                                            'MM': months,
                                            'DD': days,
                                            'other': other})

        ans_nohr = pd.Series([np.datetime64('1999-01-11'),
                              np.datetime64('2000-02-14'),
                              np.datetime64('1998-03-15')])

        ans_hr = pd.Series([np.datetime64('1999-01-11 00:00:00'),
                            np.datetime64('2000-02-14 10:00:00'),
                            np.datetime64('1998-03-15 01:00:00')])

        pdt.assert_series_equal(
            ans_nohr,
            get_raw_kp_ap_utils.convert_datetime(full_test_data_nohr))
        pdt.assert_series_equal(
            ans_hr, get_raw_kp_ap_utils.convert_datetime(full_test_data_hr))

        return

    def test_missing_dates(self):
        return

    def test_check_missing_data(self):
        return

    def test_Ap_extraction(self):
        return

    def test_Kp_extraction(self):
        return

    def test_ap_extraction(self):
        return


GFZ_KP_FIXTURE = ('testing/resources/testing_files/'
                  'testing_Kp_ap_since_1932.txt')
GFZ_AP_FIXTURE = ('testing/resources/testing_files/'
                  'testing_Kp_ap_Ap_SN_F107_since_1932.txt')

# GFZ marks missing values with -1.000 (Kp) and -1 (ap, Ap)
KP_MISSING_ROW = ('2019 10 29 12.0 13.50 32078.50000 32078.56250 '
                  '-1.000   -1 0\n')
AP_MISSING_ROW = ('2019 10 30 32079 32079.5 2540 13 ' + '-1.000 ' * 8
                  + '  -1 ' * 8 + '   -1  -1     -1.0     -1.0 0\n')


def run_extractor(func, fixture):
    """
    Runs an extract_* function on a GFZ fixture instead of raw_data/.

    The extractors have no test argument: they read 'raw_data/<file>' and
    write to extracted_data/. pandas.read_csv is redirected to the fixture
    and DataFrame.to_csv is mocked, so nothing is read from raw_data/ or
    written to extracted_data/.

    Returns
    -------
    df: pandas.DataFrame
        The DataFrame the extractor would have saved.
    read_path, save_path: str
        The paths it would have read and written.
    """

    real_read_csv = pd.read_csv

    def read_fixture(filepath_or_buffer, **kwargs):
        return real_read_csv(fixture, **kwargs)

    with mock.patch('src.get_raw_kp_ap_utils.pd.read_csv',
                    side_effect=read_fixture) as read_csv, \
            mock.patch.object(pd.DataFrame, 'to_csv',
                              autospec=True) as to_csv:
        func('since_1932.txt')

    df, save_path = to_csv.call_args.args[:2]

    return df, read_csv.call_args.kwargs['filepath_or_buffer'], save_path


class TestExtractFromGFZFiles(unittest.TestCase):

    def setUp(self):

        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

    def tearDown(self):

        self.temp_dir.cleanup()

    def fixture_with_row(self, fixture, row):
        """Copy of a fixture in the temp dir with one more data row."""

        path = self.temp_path / Path(fixture).name
        path.write_text(Path(fixture).read_text() + row)

        return path

    def test_Kp_extraction(self):

        df, read_path, save_path = run_extractor(
            get_raw_kp_ap_utils.extract_Kp, GFZ_KP_FIXTURE)

        self.assertEqual(read_path, 'raw_data/since_1932.txt')
        self.assertEqual(save_path, 'extracted_data/3hour_Kp.csv')
        # Datetime is the start of the 3 hr slot (hh.h), not its middle
        expected = pd.DataFrame({
            'Datetime': pd.date_range('2019-10-28 15:00', periods=7,
                                      freq='3h'),
            'Kp': [2.0, 2.667, 2.333, 2.667, 3.0, 0.667, 0.0]})
        pdt.assert_frame_equal(df, expected, check_freq=False)

    def test_ap_extraction(self):

        df, _, save_path = run_extractor(
            get_raw_kp_ap_utils.extract_ap, GFZ_KP_FIXTURE)

        self.assertEqual(save_path, 'extracted_data/3hour_ap.csv')
        self.assertEqual(df['Datetime'].iloc[0],
                         pd.Timestamp('2019-10-28 15:00'))
        self.assertEqual(df['ap'].tolist(), [7, 12, 9, 12, 15, 3, 0])

    def test_Ap_extraction(self):

        df, _, save_path = run_extractor(
            get_raw_kp_ap_utils.extract_Ap, GFZ_AP_FIXTURE)

        self.assertEqual(save_path, 'extracted_data/daily_Ap.csv')
        # The daily Ap column, not ap1..ap8 or SN
        expected = pd.DataFrame({
            'Datetime': pd.to_datetime(['2019-10-28', '2019-10-29']),
            'Ap': [10, 7]})
        pdt.assert_frame_equal(df, expected)

    # Bug: extract_Kp / extract_ap / extract_Ap keep GFZ's -1 missing-value
    # markers as real values, so a missing slot would enter the baselines
    # and the verification as Kp = -1 (latent: the committed extracted_data
    # has no -1 values).
    @unittest.expectedFailure
    def test_missing_Kp_ap_not_kept_as_negative(self):

        fixture = self.fixture_with_row(GFZ_KP_FIXTURE, KP_MISSING_ROW)

        for func, col in [(get_raw_kp_ap_utils.extract_Kp, 'Kp'),
                          (get_raw_kp_ap_utils.extract_ap, 'ap')]:
            df, _, _ = run_extractor(func, fixture)
            self.assertFalse((df[col] < 0).any(), col)

    @unittest.expectedFailure
    def test_missing_Ap_not_kept_as_negative(self):

        fixture = self.fixture_with_row(GFZ_AP_FIXTURE, AP_MISSING_ROW)

        df, _, _ = run_extractor(get_raw_kp_ap_utils.extract_Ap, fixture)

        self.assertFalse((df['Ap'] < 0).any())


if __name__ == '__main__':

    unittest.main()
