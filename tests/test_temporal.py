import logging
import warnings

import cftime
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from xarray.coding.cftime_offsets import get_date_type
from xarray.tests import requires_dask

from tests.fixtures import generate_dataset
from xcdat._logger import _setup_custom_logger
from xcdat.temporal import (
    TemporalAccessor,
    _contains_datetime_like_objects,
    _get_datetime_like_type,
    _infer_freq,
)

logger = _setup_custom_logger("xcdat.temporal", propagate=True)


class TestTemporalAccessor:
    def test__init__(self):
        ds: xr.Dataset = generate_dataset(
            decode_times=True, cf_compliant=False, has_bounds=True
        )
        obj = TemporalAccessor(ds)
        assert obj._dataset.identical(ds)

    def test_decorator(self):
        ds: xr.Dataset = generate_dataset(
            decode_times=True, cf_compliant=False, has_bounds=True
        )
        obj = ds.temporal
        assert obj._dataset.identical(ds)


class TestAverage:
    def test_raises_error_if_time_coords_are_not_decoded(self):
        ds: xr.Dataset = generate_dataset(
            decode_times=False, cf_compliant=False, has_bounds=True
        )

        with pytest.raises(TypeError):
            ds.temporal.average("ts")

    def test_defaults_calendar_attribute_to_standard_if_missing(self, caplog):
        # Silence warning to not pollute test suite output
        caplog.set_level(logging.CRITICAL, logger="xcdat.temporal")

        ds: xr.Dataset = generate_dataset(
            decode_times=True, cf_compliant=False, has_bounds=True
        )
        ds.ts.time.encoding = {}

        ds.temporal.average("ts")

        assert ds.temporal.calendar == "standard"

    def test_averages_for_yearly_time_series(self):
        ds = xr.Dataset(
            coords={
                "lat": [-90],
                "lon": [0],
                "time": xr.DataArray(
                    data=np.array(
                        [
                            "2000-01-01T00:00:00.000000000",
                            "2001-01-01T00:00:00.000000000",
                            "2002-01-01T00:00:00.000000000",
                            "2003-01-01T00:00:00.000000000",
                            "2004-01-01T00:00:00.000000000",
                        ],
                        dtype="datetime64[ns]",
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            }
        )
        ds.time.encoding = {"calendar": "standard"}
        ds["time_bnds"] = xr.DataArray(
            name="time_bnds",
            data=np.array(
                [
                    ["2000-01-01T00:00:00.000000000", "2001-01-01T00:00:00.000000000"],
                    ["2001-01-01T00:00:00.000000000", "2002-01-01T00:00:00.000000000"],
                    ["2002-01-01T00:00:00.000000000", "2003-01-01T00:00:00.000000000"],
                    ["2003-01-01T00:00:00.000000000", "2004-01-01T00:00:00.000000000"],
                    ["2004-01-01T00:00:00.000000000", "2005-01-01T00:00:00.000000000"],
                ],
                dtype="datetime64[ns]",
            ),
            coords={"time": ds.time},
            dims=["time", "bnds"],
            attrs={"xcdat_bounds": "True"},
        )
        ds["ts"] = xr.DataArray(
            data=np.array([[[2]], [[np.nan]], [[1]], [[1]], [[2]]]),
            coords={"lat": ds.lat, "lon": ds.lon, "time": ds.time},
            dims=["time", "lat", "lon"],
        )

        # Test averages weighted by year
        result = ds.temporal.average("ts")
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            data=np.array([[1.5]]),
            coords={"lat": expected.lat, "lon": expected.lon},
            dims=["lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "average",
                "freq": "year",
                "weighted": "True",
                "min_weight": 0.0,
            },
        )

        xr.testing.assert_identical(result, expected)

        # Test unweighted averages
        result = ds.temporal.average("ts", weighted=False)
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            data=np.array([[1.5]]),
            coords={"lat": expected.lat, "lon": expected.lon},
            dims=["lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "average",
                "freq": "year",
                "weighted": "False",
            },
        )

        xr.testing.assert_identical(result, expected)

    def test_averages_for_monthly_time_series(self):
        # Set up dataset
        ds = xr.Dataset(
            coords={
                "lat": [-90],
                "lon": [0],
                "time": xr.DataArray(
                    data=np.array(
                        [
                            "2000-01-01T00:00:00.000000000",
                            "2000-02-01T00:00:00.000000000",
                            "2000-03-01T00:00:00.000000000",
                            "2000-04-01T00:00:00.000000000",
                            "2001-02-01T00:00:00.000000000",
                        ],
                        dtype="datetime64[ns]",
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            }
        )
        ds.time.encoding = {"calendar": "standard"}

        ds["time_bnds"] = xr.DataArray(
            name="time_bnds",
            data=np.array(
                [
                    ["2000-01-01T00:00:00.000000000", "2000-02-01T00:00:00.000000000"],
                    ["2000-02-01T00:00:00.000000000", "2000-03-01T00:00:00.000000000"],
                    ["2000-03-01T00:00:00.000000000", "2000-04-01T00:00:00.000000000"],
                    ["2000-04-01T00:00:00.000000000", "2000-05-01T00:00:00.000000000"],
                    ["2001-01-01T00:00:00.000000000", "2000-03-01T00:00:00.000000000"],
                ],
                dtype="datetime64[ns]",
            ),
            coords={"time": ds.time},
            dims=["time", "bnds"],
            attrs={"xcdat_bounds": "True"},
        )
        ds["ts"] = xr.DataArray(
            data=np.array([[[2]], [[np.nan]], [[1]], [[1]], [[1]]]),
            coords={"lat": ds.lat, "lon": ds.lon, "time": ds.time},
            dims=["time", "lat", "lon"],
        )

        # Test averages weighted by month
        result = ds.temporal.average("ts")
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            data=np.array([[1.24362357]]),
            coords={"lat": expected.lat, "lon": expected.lon},
            dims=["lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "average",
                "freq": "month",
                "weighted": "True",
                "min_weight": 0.0,
            },
        )

        xr.testing.assert_allclose(result, expected)
        assert result.ts.attrs == expected.ts.attrs

        # Test unweighted averages
        result = ds.temporal.average("ts", weighted=False)
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            data=np.array([[1.25]]),
            coords={"lat": expected.lat, "lon": expected.lon},
            dims=["lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "average",
                "freq": "month",
                "weighted": "False",
            },
        )
        xr.testing.assert_allclose(result, expected)
        assert result.ts.attrs == expected.ts.attrs

    def test_averages_for_daily_time_series(self):
        ds = xr.Dataset(
            coords={
                "lat": [-90],
                "lon": [0],
                "time": xr.DataArray(
                    data=np.array(
                        [
                            "2000-01-01T00:00:00.000000000",
                            "2000-01-02T00:00:00.000000000",
                            "2000-01-03T00:00:00.000000000",
                            "2000-01-04T00:00:00.000000000",
                            "2000-01-05T00:00:00.000000000",
                        ],
                        dtype="datetime64[ns]",
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            }
        )
        ds.time.encoding = {"calendar": "standard"}

        ds["time_bnds"] = xr.DataArray(
            name="time_bnds",
            data=np.array(
                [
                    ["2000-01-01T00:00:00.000000000", "2000-01-02T00:00:00.000000000"],
                    ["2000-01-02T00:00:00.000000000", "2000-01-03T00:00:00.000000000"],
                    ["2000-01-03T00:00:00.000000000", "2000-01-04T00:00:00.000000000"],
                    ["2000-01-04T00:00:00.000000000", "2000-01-05T00:00:00.000000000"],
                    ["2000-01-05T00:00:00.000000000", "2000-01-06T00:00:00.000000000"],
                ],
                dtype="datetime64[ns]",
            ),
            coords={"time": ds.time},
            dims=["time", "bnds"],
            attrs={"xcdat_bounds": "True"},
        )
        ds["ts"] = xr.DataArray(
            data=np.array([[[2]], [[1]], [[1]], [[1]], [[1]]]),
            coords={"lat": ds.lat, "lon": ds.lon, "time": ds.time},
            dims=["time", "lat", "lon"],
        )

        # Test averages weighted by day
        result = ds.temporal.average("ts")
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            data=np.array([[1.2]]),
            coords={"lat": expected.lat, "lon": expected.lon},
            dims=["lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "average",
                "freq": "day",
                "weighted": "True",
                "min_weight": 0.0,
            },
        )

        xr.testing.assert_identical(result, expected)

        # Test unweighted averages
        result = ds.temporal.average("ts", weighted=False)
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            data=np.array([[1.2]]),
            coords={"lat": expected.lat, "lon": expected.lon},
            dims=["lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "average",
                "freq": "day",
                "weighted": "False",
            },
        )
        xr.testing.assert_identical(result, expected)

    def test_averages_for_hourly_time_series(self):
        ds = xr.Dataset(
            coords={
                "lat": [-90],
                "lon": [0],
                "time": xr.DataArray(
                    data=np.array(
                        [
                            "2000-01-01T01:00:00.000000000",
                            "2000-01-01T02:00:00.000000000",
                            "2000-01-01T03:00:00.000000000",
                            "2000-01-01T04:00:00.000000000",
                            "2000-01-01T05:00:00.000000000",
                        ],
                        dtype="datetime64[ns]",
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            }
        )
        ds.time.encoding = {"calendar": "standard"}

        ds["time_bnds"] = xr.DataArray(
            name="time_bnds",
            data=np.array(
                [
                    ["2000-01-01T01:00:00.000000000", "2000-01-01T02:00:00.000000000"],
                    ["2000-01-01T02:00:00.000000000", "2000-01-01T03:00:00.000000000"],
                    ["2000-01-01T03:00:00.000000000", "2000-01-01T04:00:00.000000000"],
                    ["2000-01-01T04:00:00.000000000", "2000-01-01T05:00:00.000000000"],
                    ["2000-01-01T05:00:00.000000000", "2000-01-01T06:00:00.000000000"],
                ],
                dtype="datetime64[ns]",
            ),
            coords={"time": ds.time},
            dims=["time", "bnds"],
            attrs={"xcdat_bounds": "True"},
        )
        ds["ts"] = xr.DataArray(
            data=np.array([[[2]], [[1]], [[1]], [[1]], [[1]]]),
            coords={"lat": ds.lat, "lon": ds.lon, "time": ds.time},
            dims=["time", "lat", "lon"],
        )

        # Test averages weighted by hour
        result = ds.temporal.average("ts")
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            data=np.array([[1.2]]),
            coords={"lat": expected.lat, "lon": expected.lon},
            dims=["lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "average",
                "freq": "hour",
                "weighted": "True",
                "min_weight": 0.0,
            },
        )

        xr.testing.assert_identical(result, expected)

        # Test unweighted averages
        result = ds.temporal.average("ts", weighted=False)
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            data=np.array([[1.2]]),
            coords={"lat": expected.lat, "lon": expected.lon},
            dims=["lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "average",
                "freq": "hour",
                "weighted": "False",
            },
        )

        xr.testing.assert_identical(result, expected)


class TestGroupAverage:
    @pytest.fixture(autouse=True)
    def setup(self):
        time = xr.DataArray(
            data=np.array(
                [
                    "2000-01-16T12:00:00.000000000",
                    "2000-03-16T12:00:00.000000000",
                    "2000-06-16T00:00:00.000000000",
                    "2000-09-16T00:00:00.000000000",
                    "2001-02-15T12:00:00.000000000",
                ],
                dtype="datetime64[ns]",
            ),
            dims=["time"],
            attrs={"axis": "T", "long_name": "time", "standard_name": "time"},
        )
        time.encoding = {"calendar": "standard"}
        time_bnds = xr.DataArray(
            name="time_bnds",
            data=np.array(
                [
                    ["2000-01-01T00:00:00.000000000", "2000-02-01T00:00:00.000000000"],
                    ["2000-03-01T00:00:00.000000000", "2000-04-01T00:00:00.000000000"],
                    ["2000-06-01T00:00:00.000000000", "2000-07-01T00:00:00.000000000"],
                    ["2000-09-01T00:00:00.000000000", "2000-10-01T00:00:00.000000000"],
                    ["2001-02-01T00:00:00.000000000", "2001-03-01T00:00:00.000000000"],
                ],
                dtype="datetime64[ns]",
            ),
            coords={"time": time},
            dims=["time", "bnds"],
            attrs={"xcdat_bounds": "True"},
        )

        self.ds = xr.Dataset(
            data_vars={"time_bnds": time_bnds},
            coords={"lat": [-90], "lon": [0], "time": time},
        )
        self.ds.time.attrs["bounds"] = "time_bnds"

        self.ds["ts"] = xr.DataArray(
            data=np.array(
                [[[2.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]], dtype="float64"
            ),
            coords={"time": self.ds.time, "lat": self.ds.lat, "lon": self.ds.lon},
            dims=["time", "lat", "lon"],
            attrs={"test_attr": "test"},
        )

    def test_raises_error_if_time_coords_are_not_decoded(self):
        ds: xr.Dataset = generate_dataset(
            decode_times=False, cf_compliant=False, has_bounds=True
        )

        with pytest.raises(TypeError):
            ds.temporal.group_average("ts", freq="year")

    def test_defaults_calendar_attribute_to_standard_if_missing(self, caplog):
        # Silence warning to not pollute test suite output
        caplog.set_level(logging.CRITICAL, logger="xcdat.temporal")

        ds: xr.Dataset = generate_dataset(
            decode_times=True, cf_compliant=False, has_bounds=True
        )
        ds.ts.time.encoding = {}

        ds.temporal.group_average("ts", freq="year")

        assert ds.temporal.calendar == "standard"

    def test_weighted_annual_averages(self):
        ds = self.ds.copy()

        result = ds.temporal.group_average("ts", "year")
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[1.25409836]], [[2.0]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 1, 1),
                            cftime.DatetimeGregorian(2001, 1, 1),
                        ],
                    ),
                    coords={
                        "time": np.array(
                            [
                                cftime.DatetimeGregorian(2000, 1, 1),
                                cftime.DatetimeGregorian(2001, 1, 1),
                            ],
                        )
                    },
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "group_average",
                "freq": "year",
                "weighted": "True",
                "min_weight": 0.0,
            },
        )

        xr.testing.assert_allclose(result, expected)
        assert result.ts.attrs == expected.ts.attrs
        assert result.time.attrs == expected.time.attrs

    def test_weighted_annual_averages_and_skipna(self):
        ds = self.ds.copy(deep=True)
        ds.ts[0] = np.nan

        result = ds.temporal.group_average("ts", "year", skipna=True)
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[1]], [[2.0]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 1, 1),
                            cftime.DatetimeGregorian(2001, 1, 1),
                        ],
                    ),
                    coords={
                        "time": np.array(
                            [
                                cftime.DatetimeGregorian(2000, 1, 1),
                                cftime.DatetimeGregorian(2001, 1, 1),
                            ],
                        )
                    },
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "group_average",
                "freq": "year",
                "weighted": "True",
                "min_weight": 0.0,
            },
        )

        xr.testing.assert_allclose(result, expected)
        assert result.ts.attrs == expected.ts.attrs
        assert result.time.attrs == expected.time.attrs

    @requires_dask
    def test_weighted_annual_averages_with_chunking(self):
        ds = self.ds.copy().chunk({"time": 2})

        result = ds.temporal.group_average("ts", "year")
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[1.25409836]], [[2.0]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 1, 1),
                            cftime.DatetimeGregorian(2001, 1, 1),
                        ],
                    ),
                    coords={
                        "time": np.array(
                            [
                                cftime.DatetimeGregorian(2000, 1, 1),
                                cftime.DatetimeGregorian(2001, 1, 1),
                            ],
                        )
                    },
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "group_average",
                "freq": "year",
                "weighted": "True",
                "min_weight": 0.0,
            },
        )

        xr.testing.assert_allclose(result, expected)
        assert result.ts.attrs == expected.ts.attrs
        assert result.time.attrs == expected.time.attrs

    def test_weighted_seasonal_averages_with_DJF(
        self,
    ):
        ds = self.ds.copy()

        result = ds.temporal.group_average(
            "ts",
            "season",
            season_config={"dec_mode": "DJF", "drop_incomplete_seasons": False},
        )
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[2.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 1, 1),
                            cftime.DatetimeGregorian(2000, 4, 1),
                            cftime.DatetimeGregorian(2000, 7, 1),
                            cftime.DatetimeGregorian(2000, 10, 1),
                            cftime.DatetimeGregorian(2001, 1, 1),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "group_average",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "drop_incomplete_seasons": "False",
                "dec_mode": "DJF",
            },
        )

        xr.testing.assert_identical(result, expected)

    @pytest.mark.parametrize(
        "min_weight, ts_data, expected_data",
        [
            # min_weight=0.0: all missing, output is all np.nan
            (
                0.0,
                np.array([[[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]]]),
                np.array([[[np.nan]], [[np.nan]], [[np.nan]]]),
            ),
            # min_weight=0.0: all present, output is weighted mean
            (
                0.0,
                np.array([[[1.0]], [[1.0]], [[2.0]], [[1.0]], [[1.0]]]),
                np.array([[[1.318681]], [[1.0]], [[1.0]]]),
            ),
            # min_weight=0.25: (2000, DJF) meet threshold;
            # (2000, MAM) below threshold (np.nan);
            # (2000, JJA) meet threshold.
            (
                0.25,
                np.array([[[np.nan]], [[1.0]], [[np.nan]], [[np.nan]], [[2.0]]]),
                np.array([[[1.0]], [[np.nan]], [[2.0]]]),
            ),
            # min_weight=0.33: (2000, DJF), (2000, MAM), (2000, JJA) all meet threshold
            (
                0.33,
                np.array([[[np.nan]], [[1.0]], [[np.nan]], [[1.0]], [[2.0]]]),
                np.array([[[1.0]], [[1.0]], [[2.0]]]),
            ),
            # min_weight=0.33: (2000, DJF) below threshold (edge case, Feb has
            # less weight); (2000, MAM), (2000, JJA) meet threshold
            (
                0.33,
                np.array([[[np.nan]], [[np.nan]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[np.nan]], [[1.0]], [[2.0]]]),
            ),
            # min_weight=0.66: (2000, DJF), (2000, MAM), (2000, JJA) all meet threshold
            (
                0.66,
                np.array([[[1.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[1.0]], [[1.0]], [[2.0]]]),
            ),
            # min_weight=1.0: all missing, output is all np.nan
            (
                1.0,
                np.array([[[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]]]),
                np.array([[[np.nan]], [[np.nan]], [[np.nan]]]),
            ),
            # min_weight=1.0: (2000, DJF) below threshold;
            # (2000, MAM), (2000, JJA) all meet threshold
            (
                1.0,
                np.array([[[np.nan]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[np.nan]], [[1.0]], [[2.0]]]),
            ),
            # min_weight=1.0: all meet threshold, output is weighted mean
            (
                1.0,
                np.array([[[1.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[1]], [[1.0]], [[2.0]]]),
            ),
        ],
    )
    def test_weighted_seasonal_averages_with_DJF_and_min_weight_threshold(
        self, min_weight, ts_data, expected_data
    ):
        time = xr.DataArray(
            data=np.array(
                [
                    "1999-12-16T00:00:00.000000000",  # (2000, DJF)
                    "2000-01-16T12:00:00.000000000",  # (2000, DJF)
                    "2000-02-15T12:00:00.000000000",  # (2000, DJF)
                    "2000-03-16T12:00:00.000000000",  # (2000, MAM)
                    "2000-06-16T00:00:00.000000000",  # (2000, JJA)
                ],
                dtype="datetime64[ns]",
            ),
            dims=["time"],
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )
        time.encoding = {"calendar": "standard"}
        time_bnds = xr.DataArray(
            name="time_bnds",
            data=np.array(
                [
                    ["1999-12-01T00:00:00.000000000", "2000-01-01T00:00:00.000000000"],
                    ["2000-01-01T00:00:00.000000000", "2000-02-01T00:00:00.000000000"],
                    ["2000-02-01T00:00:00.000000000", "2000-03-01T00:00:00.000000000"],
                    ["2000-03-01T00:00:00.000000000", "2000-04-01T00:00:00.000000000"],
                    ["2000-06-01T00:00:00.000000000", "2000-07-01T00:00:00.000000000"],
                ],
                dtype="datetime64[ns]",
            ),
            coords={"time": time},
            dims=["time", "bnds"],
            attrs={"xcdat_bounds": "True"},
        )

        ds = xr.Dataset(
            data_vars={"time_bnds": time_bnds},
            coords={"lat": [-90], "lon": [0], "time": time},
        )

        ds["ts"] = xr.DataArray(
            data=ts_data,
            coords={"time": time, "lat": ds.lat, "lon": ds.lon},
            dims=["time", "lat", "lon"],
            attrs={"test_attr": "test"},
        )

        result = ds.temporal.group_average(
            "ts",
            "season",
            season_config={"dec_mode": "DJF"},
            min_weight=min_weight,
        )
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=expected_data,
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 1, 1),
                            cftime.DatetimeGregorian(2000, 4, 1),
                            cftime.DatetimeGregorian(2000, 7, 1),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "group_average",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "drop_incomplete_seasons": "False",
                "dec_mode": "DJF",
            },
        )

        xr.testing.assert_allclose(result["ts"], expected["ts"])

    def test_weighted_seasonal_averages_with_DJF_and_drop_incomplete_seasons(self):
        ds = generate_dataset(decode_times=True, cf_compliant=True, has_bounds=True)

        result = ds.temporal.group_average(
            "ts",
            "season",
            season_config={"dec_mode": "DJF", "drop_incomplete_seasons": True},
        )

        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.ones((4, 4, 4)),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 4, 1),
                            cftime.DatetimeGregorian(2000, 7, 1),
                            cftime.DatetimeGregorian(2000, 10, 1),
                            cftime.DatetimeGregorian(2001, 1, 1),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "group_average",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "drop_incomplete_seasons": "True",
                "dec_mode": "DJF",
            },
        )

        xr.testing.assert_identical(result, expected)

    def test_weighted_seasonal_averages_with_DJF_and_drop_incomplete_djf(self):
        ds = self.ds.copy()

        result = ds.temporal.group_average(
            "ts",
            "season",
            season_config={"dec_mode": "DJF", "drop_incomplete_djf": True},
        )
        expected = ds.copy()
        # Drop the incomplete DJF seasons
        expected = expected.isel(time=slice(2, -1))
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[1]], [[1]], [[1]], [[2.0]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 4, 1),
                            cftime.DatetimeGregorian(2000, 7, 1),
                            cftime.DatetimeGregorian(2000, 10, 1),
                            cftime.DatetimeGregorian(2001, 1, 1),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "group_average",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "dec_mode": "DJF",
                "drop_incomplete_djf": "True",
            },
        )

        xr.testing.assert_identical(result, expected)

    @staticmethod
    def _daily_month_dataset() -> xr.Dataset:
        # Four complete years of daily data whose value is the calendar month.
        time = pd.date_range("2001-01-01", "2004-12-31", freq="D")
        ds = xr.Dataset(
            {"ts": ("time", time.month.values.astype("float64"))},
            coords={
                "time": xr.DataArray(
                    time, dims="time", attrs={"axis": "T", "standard_name": "time"}
                )
            },
        )

        return ds.bounds.add_missing_bounds(axes=["T"])

    @pytest.mark.parametrize(
        "season_config",
        [
            {"dec_mode": "DJF", "drop_incomplete_seasons": True},
            {"dec_mode": "DJF", "drop_incomplete_djf": True},
        ],
    )
    def test_seasonal_averages_with_DJF_drop_incomplete_on_daily_data(
        self, season_config
    ):
        ds = self._daily_month_dataset()

        with warnings.catch_warnings():
            # `drop_incomplete_djf` is deprecated and emits a warning.
            warnings.simplefilter("ignore", DeprecationWarning)
            result = ds.temporal.group_average(
                "ts", "season", season_config=season_config
            )

        # The incomplete Jan-Feb 2001 and Dec 2004 seasons are dropped entirely,
        # leaving 3 complete DJF seasons and 4 each of MAM, JJA and SON.
        assert result.time.size == 15
        assert result.time.dt.month.values[0] == 4
        assert result.time.dt.year.values[0] == 2001

        djf = result.ts.where(result.time.dt.month == 1, drop=True)
        assert djf.size == 3
        # Each DJF mean mixes Dec (12) with Jan (1) and Feb (2) days.
        assert np.all(djf.values > 4.0)
        assert np.all(djf.values < 6.0)

    def test_climatology_with_DJF_drop_incomplete_seasons_on_daily_data(self):
        ds = self._daily_month_dataset()

        result = ds.temporal.climatology(
            "ts",
            "season",
            season_config={"dec_mode": "DJF", "drop_incomplete_seasons": True},
        )

        assert result.time.size == 4
        djf = result.ts.where(result.time.dt.month == 1, drop=True).item()
        # Only complete DJF seasons (Dec 2001-Feb 2004) enter the climatology.
        expected = ds.ts.sel(time=slice("2001-12-01", "2004-02-29"))
        expected = expected.where(expected.time.dt.season == "DJF", drop=True)
        np.testing.assert_allclose(djf, expected.mean().item(), rtol=1e-2)

    def test_weighted_seasonal_averages_with_JFD(self):
        ds = self.ds.copy()

        result = ds.temporal.group_average(
            "ts",
            "season",
            season_config={"dec_mode": "JFD"},
        )
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[2.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 1, 1),
                            cftime.DatetimeGregorian(2000, 4, 1),
                            cftime.DatetimeGregorian(2000, 7, 1),
                            cftime.DatetimeGregorian(2000, 10, 1),
                            cftime.DatetimeGregorian(2001, 1, 1),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "group_average",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "drop_incomplete_seasons": "False",
                "dec_mode": "JFD",
            },
        )

        xr.testing.assert_identical(result, expected)

    @pytest.mark.parametrize(
        "min_weight, ts_data, expected_data",
        [
            # min_weight=0.0: all missing, output is all np.nan
            (
                0.0,
                np.array([[[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]]]),
                np.array([[[np.nan]], [[np.nan]], [[np.nan]]]),
            ),
            # min_weight=0.0: all present, output is weighted mean
            (
                0.0,
                np.array([[[1.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[1.50413223]], [[1.0]], [[1.0]]]),
            ),
            # min_weight=0.25: (2000, JFD) meets threshold;
            # (2000, MAM) below threshold (np.nan);
            # (2000, JJA) meets threshold
            (
                0.25,
                np.array([[[np.nan]], [[1.0]], [[np.nan]], [[1.0]], [[2.0]]]),
                np.array([[[1.6777778]], [[np.nan]], [[1.0]]]),
            ),
            # min_weight=0.33: (2000, JFD), (2000, MAM), and (2000, JJA) all
            # meet threshold
            (
                0.33,
                np.array([[[np.nan]], [[np.nan]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[2.0]], [[1.0]], [[1.0]]]),
            ),
            # min_weight=0.66: (2000, JFD) below threshold (np.nan);
            # (2000, MAM) and (2000, JJA) meet threshold
            (
                0.66,
                np.array([[[np.nan]], [[np.nan]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[np.nan]], [[1.0]], [[1.0]]]),
            ),
            # min_weight=0.66: (2000, JFD), (2000, MAM), and (2000, JJA) all
            # meet threshold
            (
                0.66,
                np.array([[[np.nan]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[1.6777778]], [[1.0]], [[1.0]]]),
            ),
            # min_weight=1.0: all missing, output is all np.nan
            (
                1.0,
                np.array([[[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]]]),
                np.array([[[np.nan]], [[np.nan]], [[np.nan]]]),
            ),
            # min_weight=1.0: (2000, JFD) below threshold (np.nan);
            # (2000, MAM) and (2000, JJA) meet threshold.
            (
                1.0,
                np.array([[[np.nan]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[np.nan]], [[1.0]], [[1.0]]]),
            ),
            # min_weight=1.0: all present, output is weighted mean
            (
                1.0,
                np.array([[[1.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[1.50413223]], [[1.0]], [[1.0]]]),
            ),
        ],
    )
    def test_weighted_seasonal_averages_with_JFD_and_min_weight_threshold(
        self, min_weight, ts_data, expected_data
    ):
        time = xr.DataArray(
            data=np.array(
                [
                    "2000-01-16T12:00:00.000000000",  # JFD
                    "2000-02-15T12:00:00.000000000",  # JFD
                    "2000-03-16T12:00:00.000000000",  # MAM
                    "2000-06-16T00:00:00.000000000",  # JJA
                    "2000-12-16T00:00:00.000000000",  # JFD
                ],
                dtype="datetime64[ns]",
            ),
            dims=["time"],
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )
        time.encoding = {"calendar": "standard"}
        time_bnds = xr.DataArray(
            name="time_bnds",
            data=np.array(
                [
                    ["2000-01-01T00:00:00.000000000", "2000-02-01T00:00:00.000000000"],
                    ["2000-02-01T00:00:00.000000000", "2000-03-01T00:00:00.000000000"],
                    ["2000-03-01T00:00:00.000000000", "2000-04-01T00:00:00.000000000"],
                    ["2000-06-01T00:00:00.000000000", "2000-07-01T00:00:00.000000000"],
                    ["2000-11-01T00:00:00.000000000", "2001-01-01T00:00:00.000000000"],
                ],
                dtype="datetime64[ns]",
            ),
            coords={"time": time},
            dims=["time", "bnds"],
            attrs={"xcdat_bounds": "True"},
        )

        ds = xr.Dataset(
            data_vars={"time_bnds": time_bnds},
            coords={"lat": [-90], "lon": [0], "time": time},
        )

        ds["ts"] = xr.DataArray(
            data=ts_data,
            coords={"time": time, "lat": ds.lat, "lon": ds.lon},
            dims=["time", "lat", "lon"],
            attrs={"test_attr": "test"},
        )

        result = ds.temporal.group_average(
            "ts",
            "season",
            season_config={"dec_mode": "JFD"},
            min_weight=min_weight,
        )
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=expected_data,
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 1, 1),
                            cftime.DatetimeGregorian(2000, 4, 1),
                            cftime.DatetimeGregorian(2000, 7, 1),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "group_average",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "drop_incomplete_seasons": "False",
                "dec_mode": "JFD",
            },
        )

        xr.testing.assert_allclose(result["ts"], expected["ts"])

    def test_raises_error_with_incorrect_custom_seasons_argument(self):
        # Test raises error with non-3 letter strings
        with pytest.raises(ValueError):
            custom_seasons = [
                ["J", "Feb", "Mar"],
                ["Apr", "May", "Jun"],
                ["Jul", "Aug", "Sep"],
                ["Oct", "Nov", "Dec"],
            ]
            self.ds.temporal.group_average(
                "ts",
                "season",
                season_config={"custom_seasons": custom_seasons},
            )

        # Test raises error if duplicate month(s) were found
        with pytest.raises(ValueError):
            custom_seasons = [
                ["Jan", "Jan", "Mar"],
                ["Apr", "May", "Jun"],
                ["Jul", "Aug", "Sep"],
                ["Oct", "Nov", "Dec"],
            ]
            self.ds.temporal.group_average(
                "ts",
                "season",
                season_config={"custom_seasons": custom_seasons},
            )

    def test_raises_error_with_dataset_that_has_no_complete_seasons(self):
        ds = self.ds.copy()
        ds = ds.isel(time=slice(0, 1))
        custom_seasons = [["Dec", "Jan"]]

        with pytest.raises(RuntimeError):
            ds.temporal.group_average(
                "ts",
                "season",
                season_config={
                    "custom_seasons": custom_seasons,
                    "drop_incomplete_seasons": True,
                },
            )

    def test_weighted_custom_seasonal_averages(self):
        ds = self.ds.copy()

        custom_seasons = [
            ["Jan", "Feb", "Mar"],
            ["Apr", "May", "Jun"],
            ["Jul", "Aug", "Sep"],
            ["Oct", "Nov", "Dec"],
        ]
        result = ds.temporal.group_average(
            "ts",
            "season",
            season_config={"custom_seasons": custom_seasons},
        )
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[1.5]], [[1.0]], [[1.0]], [[2.0]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 2, 1),
                            cftime.DatetimeGregorian(2000, 5, 1),
                            cftime.DatetimeGregorian(2000, 8, 1),
                            cftime.DatetimeGregorian(2001, 2, 1),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "group_average",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "drop_incomplete_seasons": "False",
                "custom_seasons": [
                    "JanFebMar",
                    "AprMayJun",
                    "JulAugSep",
                    "OctNovDec",
                ],
            },
        )

        xr.testing.assert_identical(result, expected)

    def test_weighted_seasonal_averages_with_custom_seasons_and_all_complete_seasons(
        self,
    ):
        ds = self.ds.copy()
        new_time = np.array(
            [
                "2000-01-16T12:00:00.000000000",
                "2000-02-15T12:00:00.000000000",
                "2000-03-16T12:00:00.000000000",
                "2000-06-16T00:00:00.000000000",
                "2000-09-16T00:00:00.000000000",
            ],
            dtype="datetime64[ns]",
        )
        ds["time"] = ds.time.copy(data=new_time)

        result = ds.temporal.group_average(
            "ts",
            "season",
            season_config={
                "custom_seasons": [["Jan", "Mar", "Jun"], ["Feb", "Sep"]],
                "drop_incomplete_seasons": True,
            },
        )
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[1.34065934]], [[1.47457627]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 3, 1),
                            cftime.DatetimeGregorian(2000, 9, 1),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "group_average",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "drop_incomplete_seasons": "True",
                "custom_seasons": ["JanMarJun", "FebSep"],
            },
        )

        xr.testing.assert_allclose(result, expected)
        assert result.ts.attrs == expected.ts.attrs

    def test_weighted_custom_seasonal_averages_drops_incomplete_seasons(self):
        ds = self.ds.copy()
        new_time = np.array(
            [
                "2000-11-16T12:00:00.000000000",
                "2000-12-16T12:00:00.000000000",
                "2001-01-16T00:00:00.000000000",
                "2001-02-16T00:00:00.000000000",
                "2001-03-16T00:00:00.000000000",
            ],
            dtype="datetime64[ns]",
        )

        ds["time"] = ds.time.copy(data=new_time)

        custom_seasons = [["Nov", "Dec"], ["Feb", "Mar", "Apr"]]

        result = ds.temporal.group_average(
            "ts",
            "season",
            season_config={
                "drop_incomplete_seasons": True,
                "custom_seasons": custom_seasons,
            },
        )
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[1.5]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array([cftime.datetime(2000, 12, 1)], dtype=object),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "group_average",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "drop_incomplete_seasons": "True",
                "custom_seasons": ["NovDec", "FebMarApr"],
            },
        )

        xr.testing.assert_identical(result, expected)

    def test_weighted_custom_seasonal_averages_with_seasons_spanning_calendar_years(
        self,
    ):
        ds = self.ds.copy()
        new_time = np.array(
            [
                "2000-11-16T12:00:00.000000000",
                "2000-12-16T12:00:00.000000000",
                "2001-01-16T00:00:00.000000000",
                "2001-02-16T00:00:00.000000000",
                "2001-03-16T00:00:00.000000000",
            ],
            dtype="datetime64[ns]",
        )
        ds["time"] = ds.time.copy(data=new_time)

        custom_seasons = [
            ["Nov", "Dec", "Jan", "Feb", "Mar"],
        ]

        result = ds.temporal.group_average(
            "ts",
            "season",
            season_config={"custom_seasons": custom_seasons},
        )
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[1.3933333]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array([cftime.datetime(2001, 1, 1)], dtype=object),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "group_average",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "drop_incomplete_seasons": "False",
                "custom_seasons": ["NovDecJanFebMar"],
            },
        )

        xr.testing.assert_allclose(result, expected)
        assert result.ts.attrs == expected.ts.attrs

    @pytest.mark.parametrize("spanning_season_first", [True, False])
    def test_custom_year_spanning_season_order(self, spanning_season_first):
        time = pd.date_range("2000-01-01", periods=48, freq="MS")
        ds = xr.Dataset(
            {"ts": ("time", np.arange(48.0))},
            coords={"time": ("time", time, {"axis": "T"})},
        ).bounds.add_missing_bounds(axes=["T"])
        seasons = [
            ["Dec", "Jan", "Feb", "Mar"],
            ["Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov"],
        ]
        if not spanning_season_first:
            seasons.reverse()

        result = ds.temporal.group_average(
            "ts",
            "season",
            season_config={
                "custom_seasons": seasons,
                "drop_incomplete_seasons": True,
            },
        )
        djfm = result.ts.where(result.time.dt.month == 2, drop=True)

        # DJFM 2001 uses Dec 2000 through Mar 2001; later years add 12 each.
        first_mean = np.average([11, 12, 13, 14], weights=[31, 31, 28, 31])
        expected = xr.DataArray(
            first_mean + np.array([0, 12, 24]),
            dims="time",
            coords={
                "time": [
                    cftime.DatetimeGregorian(year, 2, 1) for year in range(2001, 2004)
                ]
            },
        )
        xr.testing.assert_allclose(djfm, expected)

    def test_weighted_monthly_averages(self):
        ds = self.ds.copy()

        result = ds.temporal.group_average("ts", "month")
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[2.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 1, 1),
                            cftime.DatetimeGregorian(2000, 3, 1),
                            cftime.DatetimeGregorian(2000, 6, 1),
                            cftime.DatetimeGregorian(2000, 9, 1),
                            cftime.DatetimeGregorian(2001, 2, 1),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "group_average",
                "freq": "month",
                "weighted": "True",
                "min_weight": 0.0,
            },
        )

        xr.testing.assert_identical(result, expected)

    def test_weighted_monthly_averages_with_masked_data(self):
        ds = self.ds.copy()
        ds["ts"] = xr.DataArray(
            data=np.array(
                [[[2.0]], [[np.nan]], [[1.0]], [[1.0]], [[2.0]]], dtype="float64"
            ),
            coords={"time": self.ds.time, "lat": self.ds.lat, "lon": self.ds.lon},
            dims=["time", "lat", "lon"],
            attrs={"test_attr": "test"},
        )

        result = ds.temporal.group_average("ts", "month")
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[2.0]], [[np.nan]], [[1.0]], [[1.0]], [[2.0]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 1, 1),
                            cftime.DatetimeGregorian(2000, 3, 1),
                            cftime.DatetimeGregorian(2000, 6, 1),
                            cftime.DatetimeGregorian(2000, 9, 1),
                            cftime.DatetimeGregorian(2001, 2, 1),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "group_average",
                "freq": "month",
                "weighted": "True",
                "min_weight": 0.0,
            },
        )

        xr.testing.assert_identical(result, expected)

    @pytest.mark.parametrize(
        "min_weight, ts_data, expected_data",
        [
            # min_weight=0.0, all missing, output is all np.nan
            (
                0.0,
                np.array(
                    [
                        [[np.nan]],
                        [[np.nan]],
                        [[np.nan]],
                        [[np.nan]],
                        [[np.nan]],
                        [[np.nan]],
                    ]
                ),
                np.array([[[np.nan]], [[np.nan]], [[np.nan]]]),
            ),
            # min_weight=0.0, all months meet threshold, output is weighted mean.
            (
                0.0,
                np.array([[[2.0]], [[1.0]], [[3.0]], [[4.0]], [[5.0]], [[6.0]]]),
                np.array([[[1.5]], [[3.5]], [[5.5]]]),
            ),
            # min_weight=0.5, (2000, Jan) meets threshold;
            # (2000, Feb) and (2000, Mar) below threshold (np.nan).
            (
                0.5,
                np.array(
                    [
                        [[1.0]],
                        [[np.nan]],
                        [[np.nan]],
                        [[np.nan]],
                        [[np.nan]],
                        [[np.nan]],
                    ]
                ),
                np.array([[[1.0]], [[np.nan]], [[np.nan]]]),
            ),
            # min_weight=0.5, (2000, Jan) and (2000, Feb) meet threshold;
            # (2000, Mar) below threshold (np.nan).
            (
                0.5,
                np.array(
                    [[[2.0]], [[np.nan]], [[3.0]], [[np.nan]], [[np.nan]], [[np.nan]]]
                ),
                np.array([[[2.0]], [[3.0]], [[np.nan]]]),
            ),
            # min_weight=1.0, (2000, Jan) meets threshold;
            # (2000, Feb) and (2000, Mar) below threshold (np.nan).
            (
                1.0,
                np.array(
                    [[[2.0]], [[1.0]], [[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]]]
                ),
                np.array([[[1.5]], [[np.nan]], [[np.nan]]]),
            ),
            # min_weight=1.0, all months meet threshold, output is weighted mean.
            (
                1.0,
                np.array([[[2.0]], [[1.0]], [[3.0]], [[4.0]], [[5.0]], [[6.0]]]),
                np.array([[[1.5]], [[3.5]], [[5.5]]]),
            ),
        ],
    )
    def test_weighted_monthly_averages_min_weight_threshold_additional(
        self, min_weight, ts_data, expected_data
    ):
        ds = xr.Dataset(
            coords={
                "lat": [-90],
                "lon": [0],
                "time": xr.DataArray(
                    data=np.array(
                        [
                            "2000-01-01T00:00:00.000000000",  # (2000, Jan)
                            "2000-01-15T00:00:00.000000000",  # (2000, Jan)
                            "2000-02-01T00:00:00.000000000",  # (2000, Feb)
                            "2000-02-15T00:00:00.000000000",  # (2000, Feb)
                            "2000-03-01T00:00:00.000000000",  # (2000, Mar)
                            "2000-03-15T00:00:00.000000000",  # (2000, Mar)
                        ],
                        dtype="datetime64[ns]",
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            }
        )
        ds.time.encoding = {"calendar": "standard"}
        ds["time_bnds"] = xr.DataArray(
            name="time_bnds",
            data=np.array(
                [
                    ["2000-01-01T00:00:00.000000000", "2000-02-01T00:00:00.000000000"],
                    ["2000-01-01T00:00:00.000000000", "2000-02-01T00:00:00.000000000"],
                    ["2000-02-01T00:00:00.000000000", "2000-03-01T00:00:00.000000000"],
                    ["2000-02-01T00:00:00.000000000", "2000-03-01T00:00:00.000000000"],
                    ["2000-03-01T00:00:00.000000000", "2000-04-01T00:00:00.000000000"],
                    ["2000-03-01T00:00:00.000000000", "2000-04-01T00:00:00.000000000"],
                ],
                dtype="datetime64[ns]",
            ),
            coords={"time": ds.time},
            dims=["time", "bnds"],
            attrs={"xcdat_bounds": "True"},
        )
        ds["ts"] = xr.DataArray(
            data=ts_data,
            coords={"lat": ds.lat, "lon": ds.lon, "time": ds.time},
            dims=["time", "lat", "lon"],
        )
        result = ds.temporal.group_average("ts", "month", min_weight=min_weight)
        expected = ds.copy().drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=expected_data,
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 1, 1),
                            cftime.DatetimeGregorian(2000, 2, 1),
                            cftime.DatetimeGregorian(2000, 3, 1),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
        )
        xr.testing.assert_equal(result["ts"], expected["ts"])

    def test_weighted_daily_averages(self):
        ds = self.ds.copy()

        result = ds.temporal.group_average("ts", "day")
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[2.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 1, 16),
                            cftime.DatetimeGregorian(2000, 3, 16),
                            cftime.DatetimeGregorian(2000, 6, 16),
                            cftime.DatetimeGregorian(2000, 9, 16),
                            cftime.DatetimeGregorian(2001, 2, 15),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "group_average",
                "freq": "day",
                "weighted": "True",
                "min_weight": 0.0,
            },
        )

        xr.testing.assert_identical(result, expected)

    def test_weighted_hourly_averages(self):
        ds = self.ds.copy()
        ds.coords["time"].attrs["bounds"] = "time_bnds"

        result = ds.temporal.group_average("ts", "hour")
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[2]], [[1]], [[1]], [[1]], [[2]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 1, 16, 12),
                            cftime.DatetimeGregorian(2000, 3, 16, 12),
                            cftime.DatetimeGregorian(2000, 6, 16, 0),
                            cftime.DatetimeGregorian(2000, 9, 16, 0),
                            cftime.DatetimeGregorian(2001, 2, 15, 12),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "group_average",
                "freq": "hour",
                "weighted": "True",
                "min_weight": 0.0,
            },
        )

        xr.testing.assert_identical(result, expected)


class TestClimatology:
    # TODO: Update TestClimatology tests to use other numbers rather than 1's
    # for better test reliability and accuracy. This may require subsetting.
    @pytest.fixture(autouse=True)
    def setup(self):
        self.ds: xr.Dataset = generate_dataset(
            decode_times=True, cf_compliant=False, has_bounds=True
        )

    def test_raises_error_if_time_coords_are_not_decoded(self):
        ds: xr.Dataset = generate_dataset(
            decode_times=False, cf_compliant=False, has_bounds=True
        )

        with pytest.raises(TypeError):
            ds.temporal.climatology("ts", freq="year")

    def test_defaults_calendar_attribute_to_standard_if_missing(self, caplog):
        # Silence warning to not pollute test suite output
        caplog.set_level(logging.CRITICAL, logger="xcdat.temporal")

        ds: xr.Dataset = generate_dataset(
            decode_times=True, cf_compliant=False, has_bounds=True
        )
        ds.ts.time.encoding = {}

        ds.temporal.climatology("ts", freq="season")

        assert ds.temporal.calendar == "standard"

    def test_raises_error_if_reference_period_arg_is_incorrect(self):
        ds = self.ds.copy()

        with pytest.raises(ValueError):
            ds.temporal.climatology(
                "ts",
                "season",
                season_config={"dec_mode": "DJF", "drop_incomplete_seasons": True},
                reference_period=("01-01-2000", "01-01-2000"),
            )

        with pytest.raises(ValueError):
            ds.temporal.climatology(
                "ts",
                "season",
                season_config={"dec_mode": "DJF", "drop_incomplete_seasons": True},
                reference_period=("01-01-2000"),
            )

    def test_subsets_climatology_based_on_reference_period(self):
        ds = self.ds.copy()

        result = ds.temporal.climatology(
            "ts",
            "season",
            season_config={"dec_mode": "DJF", "drop_incomplete_seasons": True},
            reference_period=("2000-01-01", "2000-06-01"),
        )

        # The first month Jan/Feb are dropped (incomplete DJF). This means
        # only the MAM season will be present, with April being the middle month
        # (represented by month number 4).
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected_time = xr.DataArray(
            data=np.array([cftime.DatetimeGregorian(1, 4, 1)]),
            coords={
                "time": np.array([cftime.DatetimeGregorian(1, 4, 1)]),
            },
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.ones((1, 4, 4)),
            coords={"lat": expected.lat, "lon": expected.lon, "time": expected_time},
            dims=["time", "lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "climatology",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "dec_mode": "DJF",
                "drop_incomplete_seasons": "True",
            },
        )

        xr.testing.assert_identical(result, expected)

    def test_weighted_seasonal_climatology_with_DJF(self):
        ds = self.ds.copy()

        result = ds.temporal.climatology(
            "ts",
            "season",
            season_config={"dec_mode": "DJF", "drop_incomplete_seasons": True},
        )

        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected_time = xr.DataArray(
            data=np.array(
                [
                    cftime.DatetimeGregorian(1, 1, 1),
                    cftime.DatetimeGregorian(1, 4, 1),
                    cftime.DatetimeGregorian(1, 7, 1),
                    cftime.DatetimeGregorian(1, 10, 1),
                ],
            ),
            coords={
                "time": np.array(
                    [
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 4, 1),
                        cftime.DatetimeGregorian(1, 7, 1),
                        cftime.DatetimeGregorian(1, 10, 1),
                    ],
                ),
            },
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.ones((4, 4, 4)),
            coords={"lat": expected.lat, "lon": expected.lon, "time": expected_time},
            dims=["time", "lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "climatology",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "drop_incomplete_seasons": "True",
                "dec_mode": "DJF",
            },
        )

        xr.testing.assert_identical(result, expected)

    @pytest.mark.parametrize(
        "min_weight, ts_data, expected_data",
        [
            # min_weight=0.0: all missing (np.nan), output is all np.nan
            (
                0.0,
                np.array([[[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]]]),
                np.array([[[np.nan]], [[np.nan]], [[np.nan]]]),
            ),
            # min_weight=0.0: all present, output is weighted mean.
            (
                0.0,
                np.array([[[1.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[1.504132]], [[1.0]], [[1.0]]]),
            ),
            # min_weight=0.25: DJF, MAM, and JJA all meet threshold.
            (
                0.25,
                np.array([[[np.nan]], [[np.nan]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[2.0]], [[1.0]], [[1.0]]]),
            ),
            # min_weight=0.33: DJF, MAM, and JJA all meet threshold.
            (
                0.33,
                np.array([[[np.nan]], [[np.nan]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[2.0]], [[1.0]], [[1.0]]]),
            ),
            # min_weight=0.66: DJF below threshold (np.nan);
            # MAM, and JJA meet threshold.
            (
                0.66,
                np.array([[[np.nan]], [[np.nan]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[np.nan]], [[1.0]], [[1.0]]]),
            ),
            # min_weight=0.66: JFD, MAM, and JJA all meet threshold.
            (
                0.66,
                np.array([[[np.nan]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[1.677778]], [[1.0]], [[1.0]]]),
            ),
            # min_weight=1.0: all missing, output is all np.nan.
            (
                1.0,
                np.array([[[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]]]),
                np.array([[[np.nan]], [[np.nan]], [[np.nan]]]),
            ),
            # min_weight=1.0: DJF below threshold (np.nan);
            # MAM, and JJA meet threshold.
            (
                1.0,
                np.array([[[np.nan]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[np.nan]], [[1.0]], [[1.0]]]),
            ),
            # min_weight=1.0: All values present, output is weighted mean.
            (
                1.0,
                np.array([[[1.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[1.504132]], [[1.0]], [[1.0]]]),
            ),
        ],
    )
    def test_weighted_seasonal_climatology_with_DJF_and_min_weight_threshold(
        self, min_weight, ts_data, expected_data
    ):
        time = xr.DataArray(
            data=np.array(
                [
                    "2000-01-16T12:00:00.000000000",  # DJF
                    "2000-02-15T12:00:00.000000000",  # DJF
                    "2000-03-16T12:00:00.000000000",  # MAM
                    "2000-06-16T00:00:00.000000000",  # JJA
                    "2000-12-16T00:00:00.000000000",  # DJF
                ],
                dtype="datetime64[ns]",
            ),
            dims=["time"],
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )
        time.encoding = {"calendar": "standard"}
        time_bnds = xr.DataArray(
            name="time_bnds",
            data=np.array(
                [
                    ["2000-01-01T00:00:00.000000000", "2000-02-01T00:00:00.000000000"],
                    ["2000-02-01T00:00:00.000000000", "2000-03-01T00:00:00.000000000"],
                    ["2000-03-01T00:00:00.000000000", "2000-04-01T00:00:00.000000000"],
                    ["2000-06-01T00:00:00.000000000", "2000-07-01T00:00:00.000000000"],
                    ["2000-11-01T00:00:00.000000000", "2001-01-01T00:00:00.000000000"],
                ],
                dtype="datetime64[ns]",
            ),
            coords={"time": time},
            dims=["time", "bnds"],
            attrs={"xcdat_bounds": "True"},
        )

        ds = xr.Dataset(
            data_vars={"time_bnds": time_bnds},
            coords={"lat": [-90], "lon": [0], "time": time},
        )

        ds["ts"] = xr.DataArray(
            data=ts_data,
            coords={"time": time, "lat": ds.lat, "lon": ds.lon},
            dims=["time", "lat", "lon"],
            attrs={"test_attr": "test"},
        )

        result = ds.temporal.climatology(
            "ts",
            "season",
            season_config={"dec_mode": "DJF"},
            min_weight=min_weight,
        )
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected_time = xr.DataArray(
            data=np.array(
                [
                    cftime.DatetimeGregorian(1, 1, 1),
                    cftime.DatetimeGregorian(1, 4, 1),
                    cftime.DatetimeGregorian(1, 7, 1),
                ],
            ),
            coords={
                "time": np.array(
                    [
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 4, 1),
                        cftime.DatetimeGregorian(1, 7, 1),
                    ],
                ),
            },
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )
        expected["ts"] = xr.DataArray(
            name="ts",
            data=expected_data,
            coords={"lat": expected.lat, "lon": expected.lon, "time": expected_time},
            dims=["time", "lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "climatology",
                "freq": "season",
                "weighted": "True",
                "min_weight": min_weight,
                "drop_incomplete_seasons": "False",
                "dec_mode": "DJF",
            },
        )

        xr.testing.assert_allclose(result["ts"], expected["ts"])

    def test_raises_deprecation_warning_with_drop_incomplete_djf_season_config(self):
        # NOTE: This will test will also cover the other public APIs that
        # have drop_incomplete_djf as a season_config arg.
        ds = self.ds.copy()

        with warnings.catch_warnings(record=True) as w:
            result = ds.temporal.climatology(
                "ts",
                "season",
                season_config={"dec_mode": "DJF", "drop_incomplete_djf": True},
            )

            assert len(w) == 1
            assert issubclass(w[0].category, DeprecationWarning)
            assert str(w[0].message) == (
                "The `season_config` argument 'drop_incomplete_djf' is being deprecated. "
                "Please use 'drop_incomplete_seasons' instead."
            )

        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected_time = xr.DataArray(
            data=np.array(
                [
                    cftime.DatetimeGregorian(1, 1, 1),
                    cftime.DatetimeGregorian(1, 4, 1),
                    cftime.DatetimeGregorian(1, 7, 1),
                    cftime.DatetimeGregorian(1, 10, 1),
                ],
            ),
            coords={
                "time": np.array(
                    [
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 4, 1),
                        cftime.DatetimeGregorian(1, 7, 1),
                        cftime.DatetimeGregorian(1, 10, 1),
                    ],
                ),
            },
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.ones((4, 4, 4)),
            coords={"lat": expected.lat, "lon": expected.lon, "time": expected_time},
            dims=["time", "lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "climatology",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "drop_incomplete_djf": "True",
                "dec_mode": "DJF",
            },
        )

        xr.testing.assert_identical(result, expected)

    def test_weighted_seasonal_climatology_with_DJF_and_skipna(self):
        ds = self.ds.copy(deep=True)

        # Replace all MAM values with np.nan.
        djf_months = [3, 4, 5]
        for mon in djf_months:
            ds["ts"] = ds.ts.where(ds.ts.time.dt.month != mon, np.nan)

        result = ds.temporal.climatology(
            "ts",
            "season",
            season_config={"dec_mode": "DJF", "drop_incomplete_djf": True},
            skipna=True,
        )

        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected_time = xr.DataArray(
            data=np.array(
                [
                    cftime.DatetimeGregorian(1, 1, 1),
                    cftime.DatetimeGregorian(1, 4, 1),
                    cftime.DatetimeGregorian(1, 7, 1),
                    cftime.DatetimeGregorian(1, 10, 1),
                ],
            ),
            coords={
                "time": np.array(
                    [
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 4, 1),
                        cftime.DatetimeGregorian(1, 7, 1),
                        cftime.DatetimeGregorian(1, 10, 1),
                    ],
                ),
            },
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.ones((4, 4, 4)),
            coords={"lat": expected.lat, "lon": expected.lon, "time": expected_time},
            dims=["time", "lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "climatology",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "dec_mode": "DJF",
                "drop_incomplete_djf": "True",
            },
        )
        expected.ts[1] = np.nan

        # MAM should be np.nan
        assert result.identical(expected)

    @requires_dask
    def test_chunked_weighted_seasonal_climatology_with_DJF(self):
        ds = self.ds.copy().chunk({"time": 2})

        result = ds.temporal.climatology(
            "ts",
            "season",
            season_config={"dec_mode": "DJF", "drop_incomplete_seasons": True},
        )

        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected_time = xr.DataArray(
            data=np.array(
                [
                    cftime.DatetimeGregorian(1, 1, 1),
                    cftime.DatetimeGregorian(1, 4, 1),
                    cftime.DatetimeGregorian(1, 7, 1),
                    cftime.DatetimeGregorian(1, 10, 1),
                ],
            ),
            coords={
                "time": np.array(
                    [
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 4, 1),
                        cftime.DatetimeGregorian(1, 7, 1),
                        cftime.DatetimeGregorian(1, 10, 1),
                    ],
                ),
            },
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.ones((4, 4, 4)),
            coords={"lat": expected.lat, "lon": expected.lon, "time": expected_time},
            dims=["time", "lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "climatology",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "dec_mode": "DJF",
                "drop_incomplete_seasons": "True",
            },
        )

        xr.testing.assert_identical(result, expected)

    def test_weighted_seasonal_climatology_with_JFD(self):
        ds = self.ds.copy()

        result = ds.temporal.climatology(
            "ts", "season", season_config={"dec_mode": "JFD"}
        )

        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected_time = xr.DataArray(
            data=np.array(
                [
                    cftime.DatetimeGregorian(1, 1, 1),
                    cftime.DatetimeGregorian(1, 4, 1),
                    cftime.DatetimeGregorian(1, 7, 1),
                    cftime.DatetimeGregorian(1, 10, 1),
                ],
            ),
            coords={
                "time": np.array(
                    [
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 4, 1),
                        cftime.DatetimeGregorian(1, 7, 1),
                        cftime.DatetimeGregorian(1, 10, 1),
                    ],
                ),
            },
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.ones((4, 4, 4)),
            coords={"lat": expected.lat, "lon": expected.lon, "time": expected_time},
            dims=["time", "lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "climatology",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "drop_incomplete_seasons": "False",
                "dec_mode": "JFD",
            },
        )

        xr.testing.assert_identical(result, expected)

    @pytest.mark.parametrize(
        "min_weight, ts_data, expected_data",
        [
            # min_weight=0.0: all missing (np.nan), output is all np.nan
            (
                0.0,
                np.array([[[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]]]),
                np.array([[[np.nan]], [[np.nan]], [[np.nan]]]),
            ),
            # min_weight=0.0: all present, output is weighted mean.
            (
                0.0,
                np.array([[[1.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[1.504132]], [[1.0]], [[1.0]]]),
            ),
            # min_weight=0.25: JFD, MAM, and JJA all meet threshold.
            (
                0.25,
                np.array([[[np.nan]], [[np.nan]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[2.0]], [[1.0]], [[1.0]]]),
            ),
            # min_weight=0.33: JFD, MAM, and JJA all meet threshold.
            (
                0.33,
                np.array([[[np.nan]], [[np.nan]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[2.0]], [[1.0]], [[1.0]]]),
            ),
            # min_weight=0.66: JFD below threshold (np.nan);
            # MAM, and JJA meet threshold.
            (
                0.66,
                np.array([[[np.nan]], [[np.nan]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[np.nan]], [[1.0]], [[1.0]]]),
            ),
            # min_weight=0.66: JFD, MAM, and JJA all meet threshold.
            (
                0.66,
                np.array([[[np.nan]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[1.677778]], [[1.0]], [[1.0]]]),
            ),
            # min_weight=1.0: all missing, output is all np.nan.
            (
                1.0,
                np.array([[[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]]]),
                np.array([[[np.nan]], [[np.nan]], [[np.nan]]]),
            ),
            # min_weight=1.0: JFD below threshold (np.nan);
            # MAM, and JJA meet threshold.
            (
                1.0,
                np.array([[[np.nan]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[np.nan]], [[1.0]], [[1.0]]]),
            ),
            # min_weight=1.0: All values present, output is weighted mean.
            (
                1.0,
                np.array([[[1.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[1.504132]], [[1.0]], [[1.0]]]),
            ),
        ],
    )
    def test_weighted_seasonal_climatology_with_JFD_and_min_weight_threshold(
        self, min_weight, ts_data, expected_data
    ):
        time = xr.DataArray(
            data=np.array(
                [
                    "2000-01-16T12:00:00.000000000",  # JFD
                    "2000-02-15T12:00:00.000000000",  # JFD
                    "2000-03-16T12:00:00.000000000",  # MAM
                    "2000-06-16T00:00:00.000000000",  # JJA
                    "2000-12-16T00:00:00.000000000",  # JFD
                ],
                dtype="datetime64[ns]",
            ),
            dims=["time"],
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )
        time.encoding = {"calendar": "standard"}
        time_bnds = xr.DataArray(
            name="time_bnds",
            data=np.array(
                [
                    ["2000-01-01T00:00:00.000000000", "2000-02-01T00:00:00.000000000"],
                    ["2000-02-01T00:00:00.000000000", "2000-03-01T00:00:00.000000000"],
                    ["2000-03-01T00:00:00.000000000", "2000-04-01T00:00:00.000000000"],
                    ["2000-06-01T00:00:00.000000000", "2000-07-01T00:00:00.000000000"],
                    ["2000-11-01T00:00:00.000000000", "2001-01-01T00:00:00.000000000"],
                ],
                dtype="datetime64[ns]",
            ),
            coords={"time": time},
            dims=["time", "bnds"],
            attrs={"xcdat_bounds": "True"},
        )

        ds = xr.Dataset(
            data_vars={"time_bnds": time_bnds},
            coords={"lat": [-90], "lon": [0], "time": time},
        )

        ds["ts"] = xr.DataArray(
            data=ts_data,
            coords={"time": time, "lat": ds.lat, "lon": ds.lon},
            dims=["time", "lat", "lon"],
            attrs={"test_attr": "test"},
        )

        result = ds.temporal.climatology(
            "ts",
            "season",
            season_config={"dec_mode": "JFD"},
            min_weight=min_weight,
        )
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected_time = xr.DataArray(
            data=np.array(
                [
                    cftime.DatetimeGregorian(1, 1, 1),
                    cftime.DatetimeGregorian(1, 4, 1),
                    cftime.DatetimeGregorian(1, 7, 1),
                ],
            ),
            coords={
                "time": np.array(
                    [
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 4, 1),
                        cftime.DatetimeGregorian(1, 7, 1),
                    ],
                ),
            },
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )
        expected["ts"] = xr.DataArray(
            name="ts",
            data=expected_data,
            coords={"lat": expected.lat, "lon": expected.lon, "time": expected_time},
            dims=["time", "lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "climatology",
                "freq": "season",
                "weighted": "True",
                "min_weight": min_weight,
                "drop_incomplete_seasons": "False",
                "dec_mode": "JFD",
            },
        )

        xr.testing.assert_allclose(result["ts"], expected["ts"])

    def test_weighted_custom_seasonal_climatology(self):
        ds = self.ds.copy()

        custom_seasons = [
            ["Jan", "Feb", "Mar"],
            ["Apr", "May", "Jun"],
            ["Jul", "Aug", "Sep"],
            ["Oct", "Nov", "Dec"],
        ]
        result = ds.temporal.climatology(
            "ts", "season", season_config={"custom_seasons": custom_seasons}
        )

        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected_time = xr.DataArray(
            data=np.array(
                [
                    cftime.DatetimeGregorian(1, 2, 1),
                    cftime.DatetimeGregorian(1, 5, 1),
                    cftime.DatetimeGregorian(1, 8, 1),
                    cftime.DatetimeGregorian(1, 11, 1),
                ],
            ),
            coords={
                "time": np.array(
                    [
                        cftime.DatetimeGregorian(1, 2, 1),
                        cftime.DatetimeGregorian(1, 5, 1),
                        cftime.DatetimeGregorian(1, 8, 1),
                        cftime.DatetimeGregorian(1, 11, 1),
                    ],
                ),
            },
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )

        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.ones((4, 4, 4)),
            coords={"lat": expected.lat, "lon": expected.lon, "time": expected_time},
            dims=["time", "lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "climatology",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "drop_incomplete_seasons": "False",
                "custom_seasons": [
                    "JanFebMar",
                    "AprMayJun",
                    "JulAugSep",
                    "OctNovDec",
                ],
            },
        )

        xr.testing.assert_identical(result, expected)

    def test_weighted_custom_seasonal_climatology_with_seasons_spanning_calendar_years(
        self,
    ):
        ds = self.ds.copy()

        custom_seasons = [["Nov", "Dec", "Jan", "Feb", "Mar"]]
        result = ds.temporal.climatology(
            "ts",
            "season",
            season_config={
                "drop_incomplete_seasons": False,
                "custom_seasons": custom_seasons,
            },
        )

        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected_time = xr.DataArray(
            data=np.array(
                [cftime.DatetimeGregorian(1, 1, 1)],
            ),
            coords={
                "time": np.array(
                    [cftime.DatetimeGregorian(1, 1, 1)],
                ),
            },
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )

        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.ones((1, 4, 4)),
            coords={"lat": expected.lat, "lon": expected.lon, "time": expected_time},
            dims=["time", "lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "climatology",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "drop_incomplete_seasons": "False",
                "custom_seasons": ["NovDecJanFebMar"],
            },
        )

        xr.testing.assert_identical(result, expected)

    def test_weighted_monthly_climatology(self):
        result = self.ds.temporal.climatology("ts", "month")

        expected = self.ds.copy()
        expected = expected.drop_dims("time")
        expected_time = xr.DataArray(
            data=np.array(
                [
                    cftime.DatetimeGregorian(1, 1, 1),
                    cftime.DatetimeGregorian(1, 2, 1),
                    cftime.DatetimeGregorian(1, 3, 1),
                    cftime.DatetimeGregorian(1, 4, 1),
                    cftime.DatetimeGregorian(1, 5, 1),
                    cftime.DatetimeGregorian(1, 6, 1),
                    cftime.DatetimeGregorian(1, 7, 1),
                    cftime.DatetimeGregorian(1, 8, 1),
                    cftime.DatetimeGregorian(1, 9, 1),
                    cftime.DatetimeGregorian(1, 10, 1),
                    cftime.DatetimeGregorian(1, 11, 1),
                    cftime.DatetimeGregorian(1, 12, 1),
                ],
            ),
            coords={
                "time": np.array(
                    [
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 2, 1),
                        cftime.DatetimeGregorian(1, 3, 1),
                        cftime.DatetimeGregorian(1, 4, 1),
                        cftime.DatetimeGregorian(1, 5, 1),
                        cftime.DatetimeGregorian(1, 6, 1),
                        cftime.DatetimeGregorian(1, 7, 1),
                        cftime.DatetimeGregorian(1, 8, 1),
                        cftime.DatetimeGregorian(1, 9, 1),
                        cftime.DatetimeGregorian(1, 10, 1),
                        cftime.DatetimeGregorian(1, 11, 1),
                        cftime.DatetimeGregorian(1, 12, 1),
                    ],
                ),
            },
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )

        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.ones((12, 4, 4)),
            coords={"lat": expected.lat, "lon": expected.lon, "time": expected_time},
            dims=["time", "lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "climatology",
                "freq": "month",
                "weighted": "True",
                "min_weight": 0.0,
            },
        )

        xr.testing.assert_identical(result, expected)

    def test_weighted_monthly_climatology_with_keep_weights(self):
        ds = self.ds.isel(time=slice(12))

        result = ds.temporal.climatology("ts", "month", keep_weights=True)

        expected = xr.DataArray(
            np.ones(12),
            coords={"time_original": ds.time.rename({"time": "time_original"})},
            dims="time_original",
            name="time_wts",
        )
        xr.testing.assert_identical(result.time_wts, expected)

    def test_weighted_monthly_climatology_keeps_weights_for_reference_period(self):
        edges = pd.date_range("2000-01-01", periods=16, freq="MS")
        ds = xr.Dataset(
            {
                "ts": ("time", np.arange(edges.size - 1, dtype=float)),
                "time_bnds": (
                    ("time", "bnds"),
                    np.column_stack((edges[:-1], edges[1:])),
                ),
            },
            coords={"time": ("time", edges[:-1], {"axis": "T", "bounds": "time_bnds"})},
        )
        ds.time.encoding["calendar"] = "standard"

        result = ds.temporal.climatology(
            "ts",
            "month",
            keep_weights=True,
            reference_period=("2000-02-01", "2001-02-28"),
        )

        expected_time = ds.time.isel(time=slice(1, -1)).rename(
            {"time": "time_original"}
        )
        expected_weights = np.ones(13)
        expected_weights[[0, -1]] = [29 / 57, 28 / 57]
        expected = xr.DataArray(
            expected_weights,
            coords={"time_original": expected_time},
            dims="time_original",
            name="time_wts",
        )
        xr.testing.assert_allclose(result.time_wts, expected)

    def test_unweighted_monthly_climatology(self):
        result = self.ds.temporal.climatology("ts", "month", weighted=False)

        expected = self.ds.copy()
        expected = expected.drop_dims("time")
        expected_time = xr.DataArray(
            data=np.array(
                [
                    cftime.DatetimeGregorian(1, 1, 1),
                    cftime.DatetimeGregorian(1, 2, 1),
                    cftime.DatetimeGregorian(1, 3, 1),
                    cftime.DatetimeGregorian(1, 4, 1),
                    cftime.DatetimeGregorian(1, 5, 1),
                    cftime.DatetimeGregorian(1, 6, 1),
                    cftime.DatetimeGregorian(1, 7, 1),
                    cftime.DatetimeGregorian(1, 8, 1),
                    cftime.DatetimeGregorian(1, 9, 1),
                    cftime.DatetimeGregorian(1, 10, 1),
                    cftime.DatetimeGregorian(1, 11, 1),
                    cftime.DatetimeGregorian(1, 12, 1),
                ],
            ),
            coords={
                "time": np.array(
                    [
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 2, 1),
                        cftime.DatetimeGregorian(1, 3, 1),
                        cftime.DatetimeGregorian(1, 4, 1),
                        cftime.DatetimeGregorian(1, 5, 1),
                        cftime.DatetimeGregorian(1, 6, 1),
                        cftime.DatetimeGregorian(1, 7, 1),
                        cftime.DatetimeGregorian(1, 8, 1),
                        cftime.DatetimeGregorian(1, 9, 1),
                        cftime.DatetimeGregorian(1, 10, 1),
                        cftime.DatetimeGregorian(1, 11, 1),
                        cftime.DatetimeGregorian(1, 12, 1),
                    ],
                ),
            },
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.ones((12, 4, 4)),
            coords={"lat": expected.lat, "lon": expected.lon, "time": expected_time},
            dims=["time", "lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "climatology",
                "freq": "month",
                "weighted": "False",
            },
        )

        xr.testing.assert_identical(result, expected)

    def test_weighted_daily_climatology(self):
        result = self.ds.temporal.climatology("ts", "day", weighted=True)

        expected = self.ds.copy()
        expected = expected.drop_dims("time")
        expected_time = xr.DataArray(
            data=np.array(
                [
                    cftime.DatetimeGregorian(1, 1, 16),
                    cftime.DatetimeGregorian(1, 2, 15),
                    cftime.DatetimeGregorian(1, 3, 16),
                    cftime.DatetimeGregorian(1, 4, 16),
                    cftime.DatetimeGregorian(1, 5, 16),
                    cftime.DatetimeGregorian(1, 6, 16),
                    cftime.DatetimeGregorian(1, 7, 16),
                    cftime.DatetimeGregorian(1, 8, 16),
                    cftime.DatetimeGregorian(1, 9, 16),
                    cftime.DatetimeGregorian(1, 10, 16),
                    cftime.DatetimeGregorian(1, 11, 16),
                    cftime.DatetimeGregorian(1, 12, 16),
                ],
            ),
            coords={
                "time": np.array(
                    [
                        cftime.DatetimeGregorian(1, 1, 16),
                        cftime.DatetimeGregorian(1, 2, 15),
                        cftime.DatetimeGregorian(1, 3, 16),
                        cftime.DatetimeGregorian(1, 4, 16),
                        cftime.DatetimeGregorian(1, 5, 16),
                        cftime.DatetimeGregorian(1, 6, 16),
                        cftime.DatetimeGregorian(1, 7, 16),
                        cftime.DatetimeGregorian(1, 8, 16),
                        cftime.DatetimeGregorian(1, 9, 16),
                        cftime.DatetimeGregorian(1, 10, 16),
                        cftime.DatetimeGregorian(1, 11, 16),
                        cftime.DatetimeGregorian(1, 12, 16),
                    ],
                ),
            },
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.ones((12, 4, 4)),
            coords={"lat": expected.lat, "lon": expected.lon, "time": expected_time},
            dims=["time", "lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "climatology",
                "freq": "day",
                "weighted": "True",
                "min_weight": 0.0,
            },
        )

        xr.testing.assert_identical(result, expected)

    def test_weighted_daily_climatology_drops_leap_days_with_matching_calendar(self):
        time = xr.DataArray(
            data=np.array(
                [
                    "2000-01-16T12:00:00.000000000",
                    "2000-02-29T12:00:00.000000000",
                    "2000-06-16T00:00:00.000000000",
                    "2000-09-16T00:00:00.000000000",
                    "2001-03-15T12:00:00.000000000",
                ],
                dtype="datetime64[ns]",
            ),
            dims=["time"],
            attrs={"axis": "T", "long_name": "time", "standard_name": "time"},
        )
        time_bnds = xr.DataArray(
            name="time_bnds",
            data=np.array(
                [
                    ["2000-01-01T00:00:00.000000000", "2000-02-01T00:00:00.000000000"],
                    ["2000-02-01T00:00:00.000000000", "2000-03-01T00:00:00.000000000"],
                    ["2000-06-01T00:00:00.000000000", "2000-07-01T00:00:00.000000000"],
                    ["2000-09-01T00:00:00.000000000", "2000-10-01T00:00:00.000000000"],
                    ["2001-03-01T00:00:00.000000000", "2001-04-01T00:00:00.000000000"],
                ],
                dtype="datetime64[ns]",
            ),
            coords={"time": time},
            dims=["time", "bnds"],
            attrs={"xcdat_bounds": "True"},
        )

        ds = xr.Dataset(
            data_vars={"time_bnds": time_bnds},
            coords={"lat": [-90], "lon": [0], "time": time},
        )
        ds.time.attrs["bounds"] = "time_bnds"
        ds["ts"] = xr.DataArray(
            data=np.array(
                [[[2.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]], dtype="float64"
            ),
            coords={"time": ds.time, "lat": ds.lat, "lon": ds.lon},
            dims=["time", "lat", "lon"],
            attrs={"test_attr": "test"},
        )

        # Loop over calendars and test results.
        calendars = ["gregorian", "proleptic_gregorian", "standard"]
        for calendar in calendars:
            ds_new = ds.copy()
            ds_new.time.encoding = {"calendar": calendar}

            result = ds_new.temporal.climatology("ts", "day", weighted=True)
            expected = ds.copy()
            expected = expected.drop_dims("time")
            expected["ts"] = xr.DataArray(
                name="ts",
                data=np.array([[[2.0]], [[2.0]], [[1.0]], [[1.0]]]),
                coords={
                    "lat": expected.lat,
                    "lon": expected.lon,
                    "time": xr.DataArray(
                        data=np.array(
                            [
                                get_date_type(calendar)(1, 1, 16),
                                get_date_type(calendar)(1, 3, 15),
                                get_date_type(calendar)(1, 6, 16),
                                get_date_type(calendar)(1, 9, 16),
                            ],
                        ),
                        dims=["time"],
                        attrs={
                            "axis": "T",
                            "long_name": "time",
                            "standard_name": "time",
                            "bounds": "time_bnds",
                        },
                    ),
                },
                dims=["time", "lat", "lon"],
                attrs={
                    "test_attr": "test",
                    "operation": "temporal_avg",
                    "mode": "climatology",
                    "freq": "day",
                    "weighted": "True",
                    "min_weight": 0.0,
                },
            )

            xr.testing.assert_identical(result, expected)

    def test_weighted_daily_climatology_keeps_weights_after_dropping_leap_day(self):
        time = pd.date_range("2000-02-28", periods=4, freq="D")
        ds = xr.Dataset(
            {"ts": ("time", np.arange(4, dtype=float))},
            coords={"time": ("time", time, {"axis": "T"})},
        )
        ds.time.encoding["calendar"] = "standard"
        ds = ds.bounds.add_time_bounds(method="freq", freq="day")

        result = ds.temporal.climatology("ts", "day", keep_weights=True)

        expected_time = ds.time.isel(time=[0, 2, 3]).rename({"time": "time_original"})
        expected = xr.DataArray(
            [1.0, 1.0, 1.0],
            coords={"time_original": expected_time},
            dims="time_original",
            name="time_wts",
        )
        xr.testing.assert_identical(result.time_wts, expected)

    def test_unweighted_daily_climatology(self):
        result = self.ds.temporal.climatology("ts", "day", weighted=False)

        expected = self.ds.copy()
        expected = expected.drop_dims("time")
        expected_time = xr.DataArray(
            data=np.array(
                [
                    cftime.DatetimeGregorian(1, 1, 16),
                    cftime.DatetimeGregorian(1, 2, 15),
                    cftime.DatetimeGregorian(1, 3, 16),
                    cftime.DatetimeGregorian(1, 4, 16),
                    cftime.DatetimeGregorian(1, 5, 16),
                    cftime.DatetimeGregorian(1, 6, 16),
                    cftime.DatetimeGregorian(1, 7, 16),
                    cftime.DatetimeGregorian(1, 8, 16),
                    cftime.DatetimeGregorian(1, 9, 16),
                    cftime.DatetimeGregorian(1, 10, 16),
                    cftime.DatetimeGregorian(1, 11, 16),
                    cftime.DatetimeGregorian(1, 12, 16),
                ],
            ),
            coords={
                "time": np.array(
                    [
                        cftime.DatetimeGregorian(1, 1, 16),
                        cftime.DatetimeGregorian(1, 2, 15),
                        cftime.DatetimeGregorian(1, 3, 16),
                        cftime.DatetimeGregorian(1, 4, 16),
                        cftime.DatetimeGregorian(1, 5, 16),
                        cftime.DatetimeGregorian(1, 6, 16),
                        cftime.DatetimeGregorian(1, 7, 16),
                        cftime.DatetimeGregorian(1, 8, 16),
                        cftime.DatetimeGregorian(1, 9, 16),
                        cftime.DatetimeGregorian(1, 10, 16),
                        cftime.DatetimeGregorian(1, 11, 16),
                        cftime.DatetimeGregorian(1, 12, 16),
                    ],
                ),
            },
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.ones((12, 4, 4)),
            coords={"lat": expected.lat, "lon": expected.lon, "time": expected_time},
            dims=["time", "lat", "lon"],
            attrs={
                "operation": "temporal_avg",
                "mode": "climatology",
                "freq": "day",
                "weighted": "False",
            },
        )

        xr.testing.assert_identical(result, expected)


class TestDepartures:
    @pytest.fixture(autouse=True)
    def setup(self):
        time = xr.DataArray(
            data=np.array(
                [
                    "2000-01-16T12:00:00.000000000",
                    "2000-03-16T12:00:00.000000000",
                    "2000-06-16T00:00:00.000000000",
                    "2000-09-16T00:00:00.000000000",
                    "2001-02-15T12:00:00.000000000",
                ],
                dtype="datetime64[ns]",
            ),
            dims=["time"],
            attrs={"axis": "T", "long_name": "time", "standard_name": "time"},
        )
        time.encoding = {"calendar": "standard"}
        time_bnds = xr.DataArray(
            name="time_bnds",
            data=np.array(
                [
                    ["2000-01-01T00:00:00.000000000", "2000-02-01T00:00:00.000000000"],
                    ["2000-03-01T00:00:00.000000000", "2000-04-01T00:00:00.000000000"],
                    ["2000-06-01T00:00:00.000000000", "2000-07-01T00:00:00.000000000"],
                    ["2000-09-01T00:00:00.000000000", "2000-10-01T00:00:00.000000000"],
                    ["2001-02-01T00:00:00.000000000", "2001-03-01T00:00:00.000000000"],
                ],
                dtype="datetime64[ns]",
            ),
            coords={"time": time},
            dims=["time", "bnds"],
            attrs={"xcdat_bounds": "True"},
        )

        self.ds = xr.Dataset(
            data_vars={"time_bnds": time_bnds},
            coords={"lat": [-90], "lon": [0], "time": time},
        )
        self.ds.time.attrs["bounds"] = "time_bnds"

        self.ds["ts"] = xr.DataArray(
            data=np.array(
                [[[2.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]], dtype="float64"
            ),
            coords={"time": self.ds.time, "lat": self.ds.lat, "lon": self.ds.lon},
            dims=["time", "lat", "lon"],
            attrs={"test_attr": "test"},
        )

    def test_raises_error_if_time_coords_are_not_decoded(self):
        ds: xr.Dataset = generate_dataset(
            decode_times=False, cf_compliant=False, has_bounds=True
        )

        with pytest.raises(TypeError):
            ds.temporal.departures("ts", freq="season")

    def test_defaults_calendar_attribute_to_standard_if_missing(self, caplog):
        # Silence warning to not pollute test suite output
        caplog.set_level(logging.CRITICAL, logger="xcdat.temporal")

        ds: xr.Dataset = generate_dataset(
            decode_times=True, cf_compliant=False, has_bounds=True
        )
        ds.ts.time.encoding = {}

        ds.temporal.departures("ts", freq="season")

        assert ds.temporal.calendar == "standard"

    def test_raises_error_if_reference_period_arg_is_incorrect(self):
        ds = self.ds.copy()

        with pytest.raises(ValueError):
            ds.temporal.departures(
                "ts",
                "season",
                season_config={"dec_mode": "DJF", "drop_incomplete_seasons": True},
                reference_period=("01-01-2000", "01-01-2000"),
            )

        with pytest.raises(ValueError):
            ds.temporal.departures(
                "ts",
                "season",
                season_config={"dec_mode": "DJF", "drop_incomplete_seasons": True},
                reference_period=("01-01-2000"),
            )

    def test_seasonal_departures_relative_to_climatology_reference_period(self):
        ds = self.ds.copy()

        result = ds.temporal.departures(
            "ts",
            "season",
            weighted=True,
            season_config={"dec_mode": "DJF", "drop_incomplete_seasons": False},
            reference_period=("2000-01-01", "2000-06-01"),
        )

        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[0.0]], [[0.0]], [[np.nan]], [[np.nan]], [[0.0]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 1, 1),
                            cftime.DatetimeGregorian(2000, 4, 1),
                            cftime.DatetimeGregorian(2000, 7, 1),
                            cftime.DatetimeGregorian(2000, 10, 1),
                            cftime.DatetimeGregorian(2001, 1, 1),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "departures",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "dec_mode": "DJF",
                "drop_incomplete_seasons": "False",
            },
        )

        xr.testing.assert_identical(result, expected)

    def test_monthly_departures_relative_to_climatology_reference_period_with_same_output_freq(
        self,
    ):
        ds = self.ds.copy()

        result = ds.temporal.departures(
            "ts",
            "month",
            weighted=True,
            season_config={"dec_mode": "DJF", "drop_incomplete_seasons": True},
            reference_period=("2000-01-01", "2000-06-01"),
        )

        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[0.0]], [[0.0]], [[np.nan]], [[np.nan]], [[np.nan]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            "2000-01-16T12:00:00.000000000",
                            "2000-03-16T12:00:00.000000000",
                            "2000-06-16T00:00:00.000000000",
                            "2000-09-16T00:00:00.000000000",
                            "2001-02-15T12:00:00.000000000",
                        ],
                        dtype="datetime64[ns]",
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "departures",
                "freq": "month",
                "weighted": "True",
                "min_weight": 0.0,
            },
        )
        expected["time_bnds"] = xr.DataArray(
            name="time_bnds",
            data=np.array(
                [
                    [
                        "2000-01-01T00:00:00.000000000",
                        "2000-02-01T00:00:00.000000000",
                    ],
                    [
                        "2000-03-01T00:00:00.000000000",
                        "2000-04-01T00:00:00.000000000",
                    ],
                    [
                        "2000-06-01T00:00:00.000000000",
                        "2000-07-01T00:00:00.000000000",
                    ],
                    [
                        "2000-09-01T00:00:00.000000000",
                        "2000-10-01T00:00:00.000000000",
                    ],
                    [
                        "2001-02-01T00:00:00.000000000",
                        "2001-03-01T00:00:00.000000000",
                    ],
                ],
                dtype="datetime64[ns]",
            ),
            dims=["time", "bnds"],
            attrs={
                "xcdat_bounds": "True",
            },
        )

        xr.testing.assert_identical(result, expected)

    def test_weighted_seasonal_departures_with_DJF(self):
        ds = self.ds.copy()

        result = ds.temporal.departures(
            "ts",
            "season",
            weighted=True,
            season_config={"dec_mode": "DJF", "drop_incomplete_seasons": False},
        )

        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[0.0]], [[0.0]], [[0.0]], [[0.0]], [[0.0]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 1, 1),
                            cftime.DatetimeGregorian(2000, 4, 1),
                            cftime.DatetimeGregorian(2000, 7, 1),
                            cftime.DatetimeGregorian(2000, 10, 1),
                            cftime.DatetimeGregorian(2001, 1, 1),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "departures",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "dec_mode": "DJF",
                "drop_incomplete_seasons": "False",
            },
        )

        xr.testing.assert_identical(result, expected)

    @pytest.mark.parametrize(
        "min_weight, ts_data, expected_data",
        [
            # min_weight=0.0: all missing (np.nan), output is all np.nan
            (
                0.0,
                np.array([[[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]]]),
                np.array([[[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]]]),
            ),
            # min_weight=0.0: all present, output are departures from the mean.
            (
                0.0,
                np.array([[[2.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[-0.340659]], [[0.0]], [[0.0]], [[0.659341]]]),
            ),
            # min_weight=0.25: (2000, DJF), (2000, MAM) and (2000, JJA) meet threshold;
            # (2001, DJF) below threshold (np.nan);
            (
                0.25,
                np.array([[[np.nan]], [[np.nan]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[0.0]], [[0.0]], [[0.0]], [[np.nan]]]),
            ),
            # min_weight=0.33: (2000, DJF) and (2001, DJF) below threshold (np.nan);
            # (2000, MAM), (2000, JJA) meet threshold.
            (
                0.33,
                np.array([[[np.nan]], [[np.nan]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[np.nan]], [[0.0]], [[0.0]], [[np.nan]]]),
            ),
            # min_weight=1.0: (2000, DJF) and (2001, DJF) below threshold (np.nan);
            # (2000, MAM) and (2000, JJA) meet threshold.
            (
                0.66,
                np.array([[[np.nan]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[np.nan]], [[0.0]], [[0.0]], [[np.nan]]]),
            ),
            # min_weight=1.0: all missing, output is all np.nan.
            (
                1.0,
                np.array([[[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]]]),
                np.array([[[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]]]),
            ),
            # min_weight=1.0: (2000, DJF) and (2001, DJF) below threshold (np.nan);
            # (2000, MAM) and (2000, JJA) meet threshold.
            (
                1.0,
                np.array([[[np.nan]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[np.nan]], [[0.0]], [[0.0]], [[np.nan]]]),
            ),
            # min_weight=1.0: All values present, output are departures from the mean.
            (
                1.0,
                np.array([[[1.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[0.0]], [[0.0]], [[0.0]], [[0.0]]]),
            ),
        ],
    )
    def test_weighted_seasonal_departures_with_DJF_and_min_weight_threshold(
        self, min_weight, ts_data, expected_data
    ):
        time = xr.DataArray(
            data=np.array(
                [
                    "2000-12-16T00:00:00.000000000",  # 2001 DJF
                    "2000-01-16T12:00:00.000000000",  # 2000 DJF
                    "2000-02-15T12:00:00.000000000",  # 2000 DJF
                    "2000-03-16T12:00:00.000000000",  # 2000 MAM
                    "2000-06-16T00:00:00.000000000",  # 2000 JJA
                ],
                dtype="datetime64[ns]",
            ),
            dims=["time"],
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )
        time.encoding = {"calendar": "standard"}
        time_bnds = xr.DataArray(
            name="time_bnds",
            data=np.array(
                [
                    ["2000-12-01T00:00:00.000000000", "2001-01-01T00:00:00.000000000"],
                    ["2000-01-01T00:00:00.000000000", "2000-02-01T00:00:00.000000000"],
                    ["2000-02-01T00:00:00.000000000", "2000-03-01T00:00:00.000000000"],
                    ["2000-03-01T00:00:00.000000000", "2000-04-01T00:00:00.000000000"],
                    ["2000-06-01T00:00:00.000000000", "2000-07-01T00:00:00.000000000"],
                ],
                dtype="datetime64[ns]",
            ),
            coords={"time": time},
            dims=["time", "bnds"],
            attrs={"xcdat_bounds": "True"},
        )

        ds = xr.Dataset(
            data_vars={"time_bnds": time_bnds},
            coords={"lat": [-90], "lon": [0], "time": time},
        )

        ds["ts"] = xr.DataArray(
            data=ts_data,
            coords={"time": time, "lat": ds.lat, "lon": ds.lon},
            dims=["time", "lat", "lon"],
            attrs={"test_attr": "test"},
        )

        result = ds.sortby("time").temporal.departures(
            "ts",
            "season",
            season_config={"dec_mode": "DJF"},
            min_weight=min_weight,
        )
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=expected_data,
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 1, 1),
                            cftime.DatetimeGregorian(2000, 4, 1),
                            cftime.DatetimeGregorian(2000, 7, 1),
                            cftime.DatetimeGregorian(2001, 1, 1),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "departures",
                "freq": "season",
                "weighted": "True",
                "min_weight": min_weight,
                "dec_mode": "DJF",
                "drop_incomplete_seasons": "False",
            },
        )

        xr.testing.assert_allclose(result["ts"], expected["ts"])

    def test_weighted_seasonal_departures_with_DJF_and_skipna(self):
        ds = self.ds.copy(deep=True)

        # Replace all MAM values with np.nan.
        djf_months = [3, 4, 5]
        for mon in djf_months:
            ds["ts"] = ds.ts.where(ds.ts.time.dt.month != mon, np.nan)

        result = ds.temporal.departures(
            "ts",
            "season",
            weighted=True,
            season_config={"dec_mode": "DJF", "drop_incomplete_djf": True},
            skipna=True,
        )

        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[np.nan]], [[0.0]], [[0.0]], [[0.0]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 4, 1),
                            cftime.DatetimeGregorian(2000, 7, 1),
                            cftime.DatetimeGregorian(2000, 10, 1),
                            cftime.DatetimeGregorian(2001, 1, 1),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "departures",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "dec_mode": "DJF",
                "drop_incomplete_djf": "True",
            },
        )

        assert result.identical(expected)

    def test_weighted_seasonal_departures_with_DJF_and_keep_weights(self):
        ds = self.ds.copy()

        result = ds.temporal.departures(
            "ts",
            "season",
            weighted=True,
            keep_weights=True,
            season_config={"dec_mode": "DJF", "drop_incomplete_seasons": False},
        )

        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[0.0]], [[0.0]], [[0.0]], [[0.0]], [[0.0]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 1, 1),
                            cftime.DatetimeGregorian(2000, 4, 1),
                            cftime.DatetimeGregorian(2000, 7, 1),
                            cftime.DatetimeGregorian(2000, 10, 1),
                            cftime.DatetimeGregorian(2001, 1, 1),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "departures",
                "freq": "season",
                "weighted": "True",
                "min_weight": 0.0,
                "dec_mode": "DJF",
                "drop_incomplete_seasons": "False",
            },
        )
        expected["time_wts"] = xr.DataArray(
            name="ts",
            data=np.array([0.52542373, 1.0, 1.0, 1.0, 0.47457627]),
            coords={
                "time_original": xr.DataArray(
                    data=np.array(
                        [
                            "2000-01-16T12:00:00.000000000",
                            "2000-03-16T12:00:00.000000000",
                            "2000-06-16T00:00:00.000000000",
                            "2000-09-16T00:00:00.000000000",
                            "2001-02-15T12:00:00.000000000",
                        ],
                        dtype="datetime64[ns]",
                    ),
                    dims=["time_original"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                )
            },
            dims=["time_original"],
        )

        xr.testing.assert_allclose(result, expected)
        assert result.ts.attrs == expected.ts.attrs

    def test_custom_seasonal_departures_keep_weights_after_filtering(self):
        time = pd.date_range("2000-01-01", periods=36, freq="MS")
        ds = xr.Dataset(
            {"ts": ("time", np.arange(36.0))},
            coords={"time": ("time", time, {"axis": "T"})},
        )
        ds.time.encoding["calendar"] = "standard"
        ds = ds.bounds.add_time_bounds(method="freq", freq="month")
        # The temporary coordinate name must not shadow an existing variable.
        ds["_time_original"] = 1

        result = ds.temporal.departures(
            "ts",
            "season",
            keep_weights=True,
            season_config={
                "custom_seasons": [["Nov", "Dec", "Jan", "Feb", "Mar"]],
                "drop_incomplete_seasons": True,
            },
        )

        xr.testing.assert_identical(result["_time_original"], ds["_time_original"])
        expected_time = time[10:15].append(time[22:27])
        np.testing.assert_array_equal(result.time_original.values, expected_time)
        np.testing.assert_allclose(
            result.time_wts.values, expected_time.days_in_month / 302
        )

    def test_unweighted_seasonal_departures_with_DJF(self):
        ds = self.ds.copy()

        result = ds.temporal.departures(
            "ts",
            "season",
            weighted=False,
            season_config={"dec_mode": "DJF", "drop_incomplete_seasons": False},
        )

        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[0.0]], [[0.0]], [[0.0]], [[0.0]], [[0.0]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 1, 1),
                            cftime.DatetimeGregorian(2000, 4, 1),
                            cftime.DatetimeGregorian(2000, 7, 1),
                            cftime.DatetimeGregorian(2000, 10, 1),
                            cftime.DatetimeGregorian(2001, 1, 1),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "departures",
                "freq": "season",
                "weighted": "False",
                "drop_incomplete_seasons": "False",
                "dec_mode": "DJF",
            },
        )

        xr.testing.assert_identical(result, expected)

    @pytest.mark.parametrize(
        "season_config, reference_period, expected_values",
        [
            pytest.param({"dec_mode": "DJF"}, None, [-6.0, 6.0], id="djf"),
            pytest.param(
                {"custom_seasons": [["Nov", "Dec", "Jan", "Feb", "Mar"]]},
                None,
                [-6.0, 6.0],
                id="custom-nov-mar",
            ),
            pytest.param(
                {"dec_mode": "DJF"},
                ("2000-12-01", "2001-02-28"),
                [0.0, 12.0],
                id="djf-reference-period",
            ),
        ],
    )
    def test_seasonal_departures_across_years(
        self, season_config, reference_period, expected_values
    ):
        time = pd.date_range("2000-01-01", periods=36, freq="MS")
        ds = xr.Dataset(
            {"ts": ("time", np.arange(36.0))},
            coords={"time": ("time", time, {"axis": "T"})},
        )
        ds.time.encoding["calendar"] = "standard"

        result = ds.temporal.departures(
            "ts",
            "season",
            weighted=False,
            reference_period=reference_period,
            season_config={**season_config, "drop_incomplete_seasons": True},
        )
        winter = result.ts.where(result.time.dt.month == 1, drop=True)
        expected = xr.DataArray(
            expected_values,
            dims="time",
            coords={
                "time": [
                    cftime.DatetimeGregorian(2001, 1, 1),
                    cftime.DatetimeGregorian(2002, 1, 1),
                ]
            },
            name="ts",
        )

        xr.testing.assert_allclose(winter, expected)

    def test_unweighted_seasonal_departures_with_JFD(self):
        ds = self.ds.copy()

        result = ds.temporal.departures(
            "ts",
            "season",
            weighted=False,
            season_config={"dec_mode": "JFD"},
        )

        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=np.array([[[0.0]], [[0.0]], [[0.0]], [[0.0]], [[0.0]]]),
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 1, 1),
                            cftime.DatetimeGregorian(2000, 4, 1),
                            cftime.DatetimeGregorian(2000, 7, 1),
                            cftime.DatetimeGregorian(2000, 10, 1),
                            cftime.DatetimeGregorian(2001, 1, 1),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "departures",
                "freq": "season",
                "weighted": "False",
                "drop_incomplete_seasons": "False",
                "dec_mode": "JFD",
            },
        )

        xr.testing.assert_identical(result, expected)

    @pytest.mark.parametrize(
        "min_weight, ts_data, expected_data",
        [
            # min_weight=0.0: all missing (np.nan), output is all np.nan
            (
                0.0,
                np.array([[[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]]]),
                np.array([[[np.nan]], [[np.nan]], [[np.nan]]]),
            ),
            # min_weight=0.0: all present, output are departures from the mean.
            (
                0.0,
                np.array([[[2.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[0.0]], [[0.0]], [[0.0]]]),
            ),
            # min_weight=0.25: (2000, DJF), (2000, MAM) and (2000, JJA) meet threshold;
            (
                0.25,
                np.array([[[np.nan]], [[np.nan]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[0.0]], [[0.0]], [[0.0]]]),
            ),
            # min_weight=0.33: (2000, DJF), (2000, MAM), (2000, JJA) meet threshold.
            (
                0.33,
                np.array([[[np.nan]], [[np.nan]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[0.0]], [[0.0]], [[0.0]]]),
            ),
            # min_weight=1.0: (2000, DJF) below threshold (np.nan);
            # (2000, MAM) and (2000, JJA) meet threshold.
            (
                0.66,
                np.array([[[np.nan]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[np.nan]], [[0.0]], [[0.0]]]),
            ),
            # min_weight=1.0: all missing, output is all np.nan.
            (
                1.0,
                np.array([[[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]], [[np.nan]]]),
                np.array([[[np.nan]], [[np.nan]], [[np.nan]]]),
            ),
            # min_weight=1.0: (2000, DJF) below threshold (np.nan);
            # (2000, MAM) and (2000, JJA) meet threshold.
            (
                1.0,
                np.array([[[np.nan]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[np.nan]], [[0.0]], [[0.0]]]),
            ),
            # min_weight=1.0: All values present, output are departures from the mean.
            (
                1.0,
                np.array([[[1.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]]),
                np.array([[[0.0]], [[0.0]], [[0.0]]]),
            ),
        ],
    )
    def test_weighted_seasonal_departures_with_JFD_and_min_weight_threshold(
        self, min_weight, ts_data, expected_data
    ):
        time = xr.DataArray(
            data=np.array(
                [
                    "2000-01-16T12:00:00.000000000",  # DJF
                    "2000-02-15T12:00:00.000000000",  # DJF
                    "2000-03-16T12:00:00.000000000",  # MAM
                    "2000-06-16T00:00:00.000000000",  # JJA
                    "2000-12-16T00:00:00.000000000",  # DJF
                ],
                dtype="datetime64[ns]",
            ),
            dims=["time"],
            attrs={
                "axis": "T",
                "long_name": "time",
                "standard_name": "time",
                "bounds": "time_bnds",
            },
        )
        time.encoding = {"calendar": "standard"}
        time_bnds = xr.DataArray(
            name="time_bnds",
            data=np.array(
                [
                    ["2000-01-01T00:00:00.000000000", "2000-02-01T00:00:00.000000000"],
                    ["2000-02-01T00:00:00.000000000", "2000-03-01T00:00:00.000000000"],
                    ["2000-03-01T00:00:00.000000000", "2000-04-01T00:00:00.000000000"],
                    ["2000-06-01T00:00:00.000000000", "2000-07-01T00:00:00.000000000"],
                    ["2000-12-01T00:00:00.000000000", "2001-01-01T00:00:00.000000000"],
                ],
                dtype="datetime64[ns]",
            ),
            coords={"time": time},
            dims=["time", "bnds"],
            attrs={"xcdat_bounds": "True"},
        )

        ds = xr.Dataset(
            data_vars={"time_bnds": time_bnds},
            coords={"lat": [-90], "lon": [0], "time": time},
        )

        ds["ts"] = xr.DataArray(
            data=ts_data,
            coords={"time": time, "lat": ds.lat, "lon": ds.lon},
            dims=["time", "lat", "lon"],
            attrs={"test_attr": "test"},
        )

        result = ds.temporal.departures(
            "ts",
            "season",
            season_config={"dec_mode": "JFD"},
            min_weight=min_weight,
        )
        expected = ds.copy()
        expected = expected.drop_dims("time")
        expected["ts"] = xr.DataArray(
            name="ts",
            data=expected_data,
            coords={
                "lat": expected.lat,
                "lon": expected.lon,
                "time": xr.DataArray(
                    data=np.array(
                        [
                            cftime.DatetimeGregorian(2000, 1, 1),
                            cftime.DatetimeGregorian(2000, 4, 1),
                            cftime.DatetimeGregorian(2000, 7, 1),
                        ],
                    ),
                    dims=["time"],
                    attrs={
                        "axis": "T",
                        "long_name": "time",
                        "standard_name": "time",
                        "bounds": "time_bnds",
                    },
                ),
            },
            dims=["time", "lat", "lon"],
            attrs={
                "test_attr": "test",
                "operation": "temporal_avg",
                "mode": "departures",
                "freq": "season",
                "weighted": "True",
                "min_weight": min_weight,
                "drop_incomplete_seasons": "False",
                "dec_mode": "JFD",
            },
        )

        xr.testing.assert_allclose(result["ts"], expected["ts"])

    def test_weighted_daily_departures_drops_leap_days_with_matching_calendar(self):
        time = xr.DataArray(
            data=np.array(
                [
                    "2000-01-16T12:00:00.000000000",
                    "2000-02-29T12:00:00.000000000",
                    "2000-06-16T00:00:00.000000000",
                    "2000-09-16T00:00:00.000000000",
                    "2001-03-15T12:00:00.000000000",
                ],
                dtype="datetime64[ns]",
            ),
            dims=["time"],
            attrs={"axis": "T", "long_name": "time", "standard_name": "time"},
        )
        time_bnds = xr.DataArray(
            name="time_bnds",
            data=np.array(
                [
                    ["2000-01-01T00:00:00.000000000", "2000-02-01T00:00:00.000000000"],
                    ["2000-02-01T00:00:00.000000000", "2000-03-01T00:00:00.000000000"],
                    ["2000-06-01T00:00:00.000000000", "2000-07-01T00:00:00.000000000"],
                    ["2000-09-01T00:00:00.000000000", "2000-10-01T00:00:00.000000000"],
                    ["2001-03-01T00:00:00.000000000", "2001-04-01T00:00:00.000000000"],
                ],
                dtype="datetime64[ns]",
            ),
            coords={"time": time},
            dims=["time", "bnds"],
            attrs={"xcdat_bounds": "True"},
        )

        ds = xr.Dataset(
            data_vars={"time_bnds": time_bnds},
            coords={"lat": [-90], "lon": [0], "time": time},
        )
        ds.time.attrs["bounds"] = "time_bnds"
        ds["ts"] = xr.DataArray(
            data=np.array(
                [[[2.0]], [[1.0]], [[1.0]], [[1.0]], [[2.0]]], dtype="float64"
            ),
            coords={"time": ds.time, "lat": ds.lat, "lon": ds.lon},
            dims=["time", "lat", "lon"],
            attrs={"test_attr": "test"},
        )

        # Loop over calendars and test results.
        calendars = ["gregorian", "proleptic_gregorian", "standard"]
        for calendar in calendars:
            ds_new = ds.copy()
            ds_new.time.encoding = {"calendar": calendar}

            result = ds_new.temporal.departures("ts", "day", weighted=True)
            expected = xr.Dataset(
                coords={
                    "lat": ds.lat,
                    "lon": ds.lon,
                    "time": xr.DataArray(
                        data=np.array(
                            [
                                cftime.DatetimeGregorian(2000, 1, 16),
                                cftime.DatetimeGregorian(2000, 6, 16),
                                cftime.DatetimeGregorian(2000, 9, 16),
                                cftime.DatetimeGregorian(2001, 3, 15),
                            ],
                        ),
                        dims=["time"],
                        attrs={
                            "axis": "T",
                            "long_name": "time",
                            "standard_name": "time",
                            "bounds": "time_bnds",
                        },
                    ),
                },
                data_vars={
                    "ts": xr.DataArray(
                        name="ts",
                        data=np.array([[[0]], [[0]], [[0]], [[0]]]),
                        dims=["time", "lat", "lon"],
                        attrs={
                            "test_attr": "test",
                            "operation": "temporal_avg",
                            "mode": "departures",
                            "freq": "day",
                            "weighted": "True",
                            "min_weight": 0.0,
                        },
                    ),
                },
            )

            xr.testing.assert_identical(result, expected)


def _check_each_weight_group_adds_up_to_1(ds: xr.Dataset, weights: xr.DataArray):
    """Check that the sum of the weights in each group adds up to 1.0 (or 100%).

    Parameters
    ----------
    ds : xr.Dataset
        The dataset with the temporal accessor class attached.
    weights : xr.DataArray
        The weights to check, produced by the `_get_weights` method.
    """
    time_lengths = ds.time_bnds[:, 1] - ds.time_bnds[:, 0]
    time_lengths = time_lengths.astype(np.float64)

    grouped_time_lengths = ds.temporal._group_data(time_lengths)

    actual_sum = ds.temporal._group_data(weights).sum().values
    expected_sum = np.ones(len(grouped_time_lengths.groups))
    np.testing.assert_allclose(actual_sum, expected_sum)


class Test_GetWeights:
    class TestWeightsForAverageMode:
        @pytest.fixture(autouse=True)
        def setup(self):
            self.ds: xr.Dataset = generate_dataset(
                decode_times=True, cf_compliant=False, has_bounds=True
            )

        def test_weights_for_yearly_averages(self):
            ds = self.ds.copy()

            # Set object attrs required to test the method.
            ds.temporal.dim = "time"
            ds.temporal._mode = "average"
            ds.temporal._freq = "year"
            ds.temporal._weighted = "True"
            ds.temporal._time_bounds = ds.time_bnds
            ds.temporal._labeled_time = xr.DataArray(
                name="year",
                data=np.array(
                    [
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2001-01-01T00:00:00.000000000",
                        "2001-01-01T00:00:00.000000000",
                        "2001-01-01T00:00:00.000000000",
                    ],
                    dtype="datetime64[ns]",
                ),
                coords={"time": ds.time},
                dims=["time"],
                attrs={
                    "axis": "T",
                    "long_name": "time",
                    "standard_name": "time",
                    "bounds": "time_bnds",
                },
            )

            # Compare result of the method against the expected.
            result = ds.temporal._get_weights(ds, "ts")
            expected = np.array(
                [
                    0.08469945,
                    0.07923497,
                    0.08469945,
                    0.08196721,
                    0.08469945,
                    0.08196721,
                    0.08469945,
                    0.08469945,
                    0.08196721,
                    0.08469945,
                    0.08196721,
                    0.08469945,
                    0.34444444,
                    0.31111111,
                    0.34444444,
                ]
            )
            assert np.allclose(result, expected)

            _check_each_weight_group_adds_up_to_1(ds, result)

        def test_weights_for_monthly_averages(self):
            ds = self.ds.copy()

            # Set object attrs required to test the method.
            ds.temporal.dim = "time"
            ds.temporal._mode = "average"
            ds.temporal._freq = "month"
            ds.temporal._weighted = "True"
            ds.temporal._time_bounds = ds.time_bnds
            ds.temporal._labeled_time = xr.DataArray(
                name="month",
                data=np.array(
                    [
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 2, 1),
                        cftime.DatetimeGregorian(1, 3, 1),
                        cftime.DatetimeGregorian(1, 4, 1),
                        cftime.DatetimeGregorian(1, 5, 1),
                        cftime.DatetimeGregorian(1, 6, 1),
                        cftime.DatetimeGregorian(1, 7, 1),
                        cftime.DatetimeGregorian(1, 8, 1),
                        cftime.DatetimeGregorian(1, 9, 1),
                        cftime.DatetimeGregorian(1, 10, 1),
                        cftime.DatetimeGregorian(1, 11, 1),
                        cftime.DatetimeGregorian(1, 12, 1),
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 2, 1),
                        cftime.DatetimeGregorian(1, 12, 1),
                    ],
                ),
                coords={"time": ds.time},
                attrs={
                    "axis": "T",
                    "long_name": "time",
                    "standard_name": "time",
                    "bounds": "time_bnds",
                },
            )

            # Compare result of the method against the expected.
            result = ds.temporal._get_weights(ds, "ts")
            expected = np.array(
                [
                    0.5,
                    0.50877193,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    0.5,
                    0.5,
                    # This is a leap year month, so the weight is less.
                    0.49122807,
                    0.5,
                ]
            )
            assert np.allclose(result, expected)

            _check_each_weight_group_adds_up_to_1(ds, result)

    class TestWeightsForGroupAverageMode:
        @pytest.fixture(autouse=True)
        def setup(self):
            self.ds: xr.Dataset = generate_dataset(
                decode_times=True, cf_compliant=False, has_bounds=True
            )

        def test_weights_for_yearly_averages(self):
            ds = self.ds.copy()

            # Set object attrs required to test the method.
            ds.temporal.dim = "time"
            ds.temporal._mode = "group_average"
            ds.temporal._freq = "year"
            ds.temporal._weighted = "True"
            ds.temporal._time_bounds = ds.time_bnds
            ds.temporal._labeled_time = xr.DataArray(
                name="year",
                data=np.array(
                    [
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        "2001-01-01T00:00:00.000000000",
                        "2001-01-01T00:00:00.000000000",
                        "2001-01-01T00:00:00.000000000",
                    ],
                    dtype="datetime64[ns]",
                ),
                coords={"time": ds.time},
                dims=["time"],
                attrs={
                    "axis": "T",
                    "long_name": "time",
                    "standard_name": "time",
                    "bounds": "time_bnds",
                },
            )

            # Compare result of the method against the expected.
            result = ds.temporal._get_weights(ds, "ts")
            expected = np.array(
                [
                    0.08469945,
                    0.07923497,
                    0.08469945,
                    0.08196721,
                    0.08469945,
                    0.08196721,
                    0.08469945,
                    0.08469945,
                    0.08196721,
                    0.08469945,
                    0.08196721,
                    0.08469945,
                    0.34444444,
                    0.31111111,
                    0.34444444,
                ]
            )
            assert np.allclose(result, expected)

            _check_each_weight_group_adds_up_to_1(ds, result)

        def test_weights_for_monthly_averages(self):
            ds = self.ds.copy()

            # Set object attrs required to test the method.
            ds.temporal.dim = "time"
            ds.temporal._mode = "group_average"
            ds.temporal._freq = "month"
            ds.temporal._weighted = "True"
            ds.temporal._time_bounds = ds.time_bnds
            ds.temporal._labeled_time = xr.DataArray(
                name="year_month",
                data=np.array(
                    [
                        "2000-01-01T00:00:00.000000000",
                        "2000-02-01T00:00:00.000000000",
                        "2000-03-01T00:00:00.000000000",
                        "2000-04-01T00:00:00.000000000",
                        "2000-05-01T00:00:00.000000000",
                        "2000-06-01T00:00:00.000000000",
                        "2000-07-01T00:00:00.000000000",
                        "2000-08-01T00:00:00.000000000",
                        "2000-09-01T00:00:00.000000000",
                        "2000-10-01T00:00:00.000000000",
                        "2000-11-01T00:00:00.000000000",
                        "2000-12-01T00:00:00.000000000",
                        "2001-01-01T00:00:00.000000000",
                        "2001-02-01T00:00:00.000000000",
                        "2001-12-01T00:00:00.000000000",
                    ],
                    dtype="datetime64[ns]",
                ),
                coords={"time": ds.time},
                dims=["time"],
                attrs={
                    "axis": "T",
                    "long_name": "time",
                    "standard_name": "time",
                    "bounds": "time_bnds",
                },
            )

            # Compare result of the method against the expected.
            result = ds.temporal._get_weights(ds, "ts")
            expected = np.ones(15)
            assert np.allclose(result, expected)

            _check_each_weight_group_adds_up_to_1(ds, result)

        def test_weights_for_seasonal_averages_with_DJF_and_drop_incomplete_seasons(
            self,
        ):
            ds = self.ds.copy()

            # Replace time and time bounds with incomplete seasons removed
            ds = ds.drop_dims("time")
            ds.coords["time"] = xr.DataArray(
                data=np.array(
                    [
                        "2000-03-16T12:00:00.000000000",
                        "2000-04-16T00:00:00.000000000",
                        "2000-05-16T12:00:00.000000000",
                        "2000-06-16T00:00:00.000000000",
                        "2000-07-16T12:00:00.000000000",
                        "2000-08-16T12:00:00.000000000",
                        "2000-09-16T00:00:00.000000000",
                        "2000-10-16T12:00:00.000000000",
                        "2000-11-16T00:00:00.000000000",
                        "2000-12-16T12:00:00.000000000",
                        "2001-01-16T12:00:00.000000000",
                        "2001-02-15T00:00:00.000000000",
                    ],
                    dtype="datetime64[ns]",
                ),
                dims=["time"],
                attrs={
                    "axis": "T",
                    "long_name": "time",
                    "standard_name": "time",
                    "bounds": "time_bnds",
                },
            )
            ds.time.encoding = {"calendar": "standard"}
            ds["ts"] = xr.DataArray(
                name="ts",
                data=np.ones((12, 4, 4)),
                coords={"time": ds.time, "lat": ds.lat, "lon": ds.lon},
                dims=["time", "lat", "lon"],
            )
            ds["time_bnds"] = xr.DataArray(
                name="time_bnds",
                data=np.array(
                    [
                        [
                            "2000-03-01T00:00:00.000000000",
                            "2000-04-01T00:00:00.000000000",
                        ],
                        [
                            "2000-04-01T00:00:00.000000000",
                            "2000-05-01T00:00:00.000000000",
                        ],
                        [
                            "2000-05-01T00:00:00.000000000",
                            "2000-06-01T00:00:00.000000000",
                        ],
                        [
                            "2000-06-01T00:00:00.000000000",
                            "2000-07-01T00:00:00.000000000",
                        ],
                        [
                            "2000-07-01T00:00:00.000000000",
                            "2000-08-01T00:00:00.000000000",
                        ],
                        [
                            "2000-08-01T00:00:00.000000000",
                            "2000-09-01T00:00:00.000000000",
                        ],
                        [
                            "2000-09-01T00:00:00.000000000",
                            "2000-10-01T00:00:00.000000000",
                        ],
                        [
                            "2000-10-01T00:00:00.000000000",
                            "2000-11-01T00:00:00.000000000",
                        ],
                        [
                            "2000-11-01T00:00:00.000000000",
                            "2000-12-01T00:00:00.000000000",
                        ],
                        [
                            "2000-12-01T00:00:00.000000000",
                            "2001-01-01T00:00:00.000000000",
                        ],
                        [
                            "2001-01-01T00:00:00.000000000",
                            "2001-02-01T00:00:00.000000000",
                        ],
                        [
                            "2001-02-01T00:00:00.000000000",
                            "2001-03-01T00:00:00.000000000",
                        ],
                    ],
                    dtype="datetime64[ns]",
                ),
                coords={"time": ds.time},
                dims=["time", "bnds"],
                attrs={
                    "xcdat_bounds": "True",
                },
            )

            # Set object attrs required to test the method.
            ds.temporal.dim = "time"
            ds.temporal._mode = "group_average"
            ds.temporal._freq = "season"
            ds.temporal._weighted = "True"
            ds.temporal._season_config = {"dec_mode": "DJF"}
            ds.temporal._time_bounds = ds.time_bnds
            ds.temporal._labeled_time = xr.DataArray(
                name="year_season",
                data=np.array(
                    [
                        # 2000 MAM
                        "2000-04-01T00:00:00.000000000",
                        "2000-04-01T00:00:00.000000000",
                        "2000-04-01T00:00:00.000000000",
                        # 2000 JJA
                        "2000-07-01T00:00:00.000000000",
                        "2000-07-01T00:00:00.000000000",
                        "2000-07-01T00:00:00.000000000",
                        # 2000 SON
                        "2000-10-01T00:00:00.000000000",
                        "2000-10-01T00:00:00.000000000",
                        "2000-10-01T00:00:00.000000000",
                        # 2001 DJF
                        "2001-01-01T00:00:00.000000000",
                        "2001-01-01T00:00:00.000000000",
                        "2001-01-01T00:00:00.000000000",
                    ],
                    dtype="datetime64[ns]",
                ),
                coords={"time": ds.time},
                dims=["time"],
                attrs={
                    "axis": "T",
                    "long_name": "time",
                    "standard_name": "time",
                    "bounds": "time_bnds",
                },
            )

            # Compare result of the method against the expected.
            result = ds.temporal._get_weights(ds, "ts")
            expected = np.array(
                [
                    0.33695652,
                    0.32608696,
                    0.33695652,
                    0.32608696,
                    0.33695652,
                    0.33695652,
                    0.32967033,
                    0.34065934,
                    0.32967033,
                    0.34444444,
                    0.34444444,
                    0.31111111,
                ]
            )
            assert np.allclose(result, expected, equal_nan=True)

            _check_each_weight_group_adds_up_to_1(ds, result)

        def test_weights_for_seasonal_averages_with_JFD(self):
            ds = self.ds.copy()

            # Set object attrs required to test the method.
            ds.temporal.dim = "time"
            ds.temporal._mode = "group_average"
            ds.temporal._freq = "season"
            ds.temporal._weighted = "True"
            ds.temporal._season_config = {"dec_mode": "JDF"}
            ds.temporal._time_bounds = ds.time_bnds
            ds.temporal._labeled_time = xr.DataArray(
                name="year_season",
                data=np.array(
                    [
                        # 2000 JFD
                        "2000-01-01T00:00:00.000000000",
                        "2000-01-01T00:00:00.000000000",
                        # 2000 MAM
                        "2000-04-01T00:00:00.000000000",
                        "2000-04-01T00:00:00.000000000",
                        "2000-04-01T00:00:00.000000000",
                        # 2000 JJA
                        "2000-07-01T00:00:00.000000000",
                        "2000-07-01T00:00:00.000000000",
                        "2000-07-01T00:00:00.000000000",
                        # 2000 SON
                        "2000-10-01T00:00:00.000000000",
                        "2000-10-01T00:00:00.000000000",
                        "2000-10-01T00:00:00.000000000",
                        # 2000 JFD
                        "2000-01-01T00:00:00.000000000",
                        # 2001 JFD
                        "2001-01-01T00:00:00.000000000",
                        "2001-01-01T00:00:00.000000000",
                        "2001-01-01T00:00:00.000000000",
                    ],
                    dtype="datetime64[ns]",
                ),
                coords={"time": ds.time},
                dims=["time"],
                attrs={
                    "axis": "T",
                    "long_name": "time",
                    "standard_name": "time",
                    "bounds": "time_bnds",
                },
            )

            # Compare result of the method against the expected.
            result = ds.temporal._get_weights(ds, "ts")
            expected = np.array(
                [
                    0.34065934,
                    0.31868132,
                    0.33695652,
                    0.32608696,
                    0.33695652,
                    0.32608696,
                    0.33695652,
                    0.33695652,
                    0.32967033,
                    0.34065934,
                    0.32967033,
                    0.34065934,
                    0.34444444,
                    0.31111111,
                    0.34444444,
                ]
            )
            assert np.allclose(result, expected)

            _check_each_weight_group_adds_up_to_1(ds, result)

        def test_custom_season_time_series_weights(self):
            ds = self.ds.copy()

            # Set object attrs required to test the method.
            ds.temporal.dim = "time"
            ds.temporal._mode = "group_average"
            ds.temporal._freq = "season"
            ds.temporal._weighted = "True"
            ds.temporal._time_bounds = ds.time_bnds
            ds.temporal._season_config = {
                "custom_seasons": {
                    "JanFebMar": ["Jan", "Feb", "Mar"],
                    "AprMayJun": ["Apr", "May", "Jun"],
                    "JulAugSep": ["Jul", "Aug", "Sep"],
                    "OctNovDec": ["Oct", "Nov", "Dec"],
                }
            }

            ds.temporal._labeled_time = xr.DataArray(
                name="year_season",
                data=np.array(
                    [
                        # 2000 JanFebMar
                        "2000-02-01T00:00:00.000000000",
                        "2000-02-01T00:00:00.000000000",
                        "2000-02-01T00:00:00.000000000",
                        # 2000 AprMayJun
                        "2000-05-01T00:00:00.000000000",
                        "2000-05-01T00:00:00.000000000",
                        "2000-05-01T00:00:00.000000000",
                        # 2000 JunAugSep
                        "2000-08-01T00:00:00.000000000",
                        "2000-08-01T00:00:00.000000000",
                        "2000-08-01T00:00:00.000000000",
                        # 2000 OctNovDec
                        "2000-11-01T00:00:00.000000000",
                        "2000-11-01T00:00:00.000000000",
                        "2000-11-01T00:00:00.000000000",
                        # 2001 JanFebMar
                        "2001-02-01T00:00:00.000000000",
                        "2001-02-01T00:00:00.000000000",
                        "2002-02-01T00:00:00.000000000",
                    ],
                    dtype="datetime64[ns]",
                ),
                coords={"time": ds.time},
                dims=["time"],
                attrs={
                    "axis": "T",
                    "long_name": "time",
                    "standard_name": "time",
                    "bounds": "time_bnds",
                },
            )

            # Compare result of the method against the expected.
            result = ds.temporal._get_weights(ds, "ts")
            expected = np.array(
                [
                    0.34065934,
                    0.31868132,
                    0.34065934,
                    0.32967033,
                    0.34065934,
                    0.32967033,
                    0.33695652,
                    0.33695652,
                    0.32608696,
                    0.33695652,
                    0.32608696,
                    0.33695652,
                    0.52542373,
                    0.47457627,
                    1.0,
                ]
            )
            assert np.allclose(result, expected)

            _check_each_weight_group_adds_up_to_1(ds, result)

        def test_weights_for_daily_averages(self):
            ds = self.ds.copy()

            # Set object attrs required to test the method.
            ds.temporal.dim = "time"
            ds.temporal._mode = "group_average"
            ds.temporal._freq = "day"
            ds.temporal._weighted = "True"
            ds.temporal._time_bounds = ds.time_bnds
            ds.temporal._labeled_time = xr.DataArray(
                name="year_month_day",
                data=np.array(
                    [
                        "2000-01-16T00:00:00.000000000",
                        "2000-02-15T00:00:00.000000000",
                        "2000-03-16T00:00:00.000000000",
                        "2000-04-16T00:00:00.000000000",
                        "2000-05-16T00:00:00.000000000",
                        "2000-06-16T00:00:00.000000000",
                        "2000-07-16T00:00:00.000000000",
                        "2000-08-16T00:00:00.000000000",
                        "2000-09-16T00:00:00.000000000",
                        "2000-10-16T00:00:00.000000000",
                        "2000-11-16T00:00:00.000000000",
                        "2000-12-16T00:00:00.000000000",
                        "2001-01-16T00:00:00.000000000",
                        "2001-02-15T00:00:00.000000000",
                        "2001-12-16T00:00:00.000000000",
                    ],
                    dtype="datetime64[ns]",
                ),
                coords={"time": ds.time},
                dims=["time"],
                attrs={
                    "axis": "T",
                    "long_name": "time",
                    "standard_name": "time",
                    "bounds": "time_bnds",
                },
            )

            # Compare result of the method against the expected.
            result = ds.temporal._get_weights(ds, "ts")
            expected = np.ones(15)
            assert np.allclose(result, expected)

        def test_weights_for_hourly_averages(self):
            ds = self.ds.copy()

            # Set object attrs required to test the method.
            ds.temporal.dim = "time"
            ds.temporal._mode = "group_average"
            ds.temporal._freq = "hour"
            ds.temporal._weighted = "True"
            ds.temporal._season_config = {"dec_mode": "JDF"}
            ds.temporal._time_bounds = ds.time_bnds
            ds.temporal._labeled_time = xr.DataArray(
                name="year_month_day_hour",
                data=np.array(
                    [
                        "2000-01-16T12:00:00.000000000",
                        "2000-02-15T12:00:00.000000000",
                        "2000-03-16T12:00:00.000000000",
                        "2000-04-16T00:00:00.000000000",
                        "2000-05-16T12:00:00.000000000",
                        "2000-06-16T00:00:00.000000000",
                        "2000-07-16T12:00:00.000000000",
                        "2000-08-16T12:00:00.000000000",
                        "2000-09-16T00:00:00.000000000",
                        "2000-10-16T12:00:00.000000000",
                        "2000-11-16T00:00:00.000000000",
                        "2000-12-16T12:00:00.000000000",
                        "2001-01-16T12:00:00.000000000",
                        "2001-02-15T00:00:00.000000000",
                        "2001-12-16T12:00:00.000000000",
                    ],
                    dtype="datetime64[ns]",
                ),
                coords={"time": ds.time},
                dims=["time"],
                attrs={
                    "axis": "T",
                    "long_name": "time",
                    "standard_name": "time",
                    "bounds": "time_bnds",
                },
            )

            # Compare result of the method against the expected.
            result = ds.temporal._get_weights(ds, "ts")
            expected = np.ones(15)
            assert np.allclose(result, expected)

            _check_each_weight_group_adds_up_to_1(ds, result)

    class TestWeightsForClimatologyMode:
        @pytest.fixture(autouse=True)
        def setup(self):
            self.ds: xr.Dataset = generate_dataset(
                decode_times=True, cf_compliant=False, has_bounds=True
            )

        def test_weights_for_seasonal_climatology_with_DJF(self):
            ds = self.ds.copy()

            # Replace time and time bounds with incomplete seasons removed
            ds = ds.drop_dims("time")
            ds.coords["time"] = xr.DataArray(
                data=np.array(
                    [
                        "2000-03-16T12:00:00.000000000",
                        "2000-04-16T00:00:00.000000000",
                        "2000-05-16T12:00:00.000000000",
                        "2000-06-16T00:00:00.000000000",
                        "2000-07-16T12:00:00.000000000",
                        "2000-08-16T12:00:00.000000000",
                        "2000-09-16T00:00:00.000000000",
                        "2000-10-16T12:00:00.000000000",
                        "2000-11-16T00:00:00.000000000",
                        "2000-12-16T12:00:00.000000000",
                        "2001-01-16T12:00:00.000000000",
                        "2001-02-15T00:00:00.000000000",
                    ],
                    dtype="datetime64[ns]",
                ),
                dims=["time"],
                attrs={
                    "axis": "T",
                    "long_name": "time",
                    "standard_name": "time",
                    "bounds": "time_bnds",
                },
            )
            ds.time.encoding = {"calendar": "standard"}
            ds["ts"] = xr.DataArray(
                name="ts",
                data=np.ones((12, 4, 4)),
                coords={"time": ds.time, "lat": ds.lat, "lon": ds.lon},
                dims=["time", "lat", "lon"],
            )
            ds["time_bnds"] = xr.DataArray(
                name="time_bnds",
                data=np.array(
                    [
                        [
                            "2000-03-01T00:00:00.000000000",
                            "2000-04-01T00:00:00.000000000",
                        ],
                        [
                            "2000-04-01T00:00:00.000000000",
                            "2000-05-01T00:00:00.000000000",
                        ],
                        [
                            "2000-05-01T00:00:00.000000000",
                            "2000-06-01T00:00:00.000000000",
                        ],
                        [
                            "2000-06-01T00:00:00.000000000",
                            "2000-07-01T00:00:00.000000000",
                        ],
                        [
                            "2000-07-01T00:00:00.000000000",
                            "2000-08-01T00:00:00.000000000",
                        ],
                        [
                            "2000-08-01T00:00:00.000000000",
                            "2000-09-01T00:00:00.000000000",
                        ],
                        [
                            "2000-09-01T00:00:00.000000000",
                            "2000-10-01T00:00:00.000000000",
                        ],
                        [
                            "2000-10-01T00:00:00.000000000",
                            "2000-11-01T00:00:00.000000000",
                        ],
                        [
                            "2000-11-01T00:00:00.000000000",
                            "2000-12-01T00:00:00.000000000",
                        ],
                        [
                            "2000-12-01T00:00:00.000000000",
                            "2001-01-01T00:00:00.000000000",
                        ],
                        [
                            "2001-01-01T00:00:00.000000000",
                            "2001-02-01T00:00:00.000000000",
                        ],
                        [
                            "2001-02-01T00:00:00.000000000",
                            "2001-03-01T00:00:00.000000000",
                        ],
                    ],
                    dtype="datetime64[ns]",
                ),
                coords={"time": ds.time},
                dims=["time", "bnds"],
                attrs={
                    "xcdat_bounds": "True",
                },
            )

            # Set object attrs required to test the method.
            ds.temporal.dim = "time"
            ds.temporal._mode = "climatology"
            ds.temporal._freq = "season"
            ds.temporal._weighted = "True"
            ds.temporal._season_config = {"dec_mode": "DJF"}
            ds.temporal._time_bounds = ds.time_bnds
            ds.temporal._labeled_time = xr.DataArray(
                name="season",
                data=np.array(
                    [
                        cftime.DatetimeGregorian(1, 4, 1),
                        cftime.DatetimeGregorian(1, 4, 1),
                        cftime.DatetimeGregorian(1, 4, 1),
                        cftime.DatetimeGregorian(1, 7, 1),
                        cftime.DatetimeGregorian(1, 7, 1),
                        cftime.DatetimeGregorian(1, 7, 1),
                        cftime.DatetimeGregorian(1, 10, 1),
                        cftime.DatetimeGregorian(1, 10, 1),
                        cftime.DatetimeGregorian(1, 10, 1),
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 1, 1),
                    ],
                ),
                coords={"time": ds.time},
                dims=["time"],
                attrs={
                    "axis": "T",
                    "long_name": "time",
                    "standard_name": "time",
                    "bounds": "time_bnds",
                },
            )
            # Compare result of the method against the expected.
            result = ds.temporal._get_weights(ds, "ts")
            expected = np.array(
                [
                    0.33695652,
                    0.32608696,
                    0.33695652,
                    0.32608696,
                    0.33695652,
                    0.33695652,
                    0.32967033,
                    0.34065934,
                    0.32967033,
                    0.34444444,
                    0.34444444,
                    0.31111111,
                ]
            )

            assert np.allclose(result, expected, equal_nan=True)

            _check_each_weight_group_adds_up_to_1(ds, result)

        def test_weights_for_seasonal_climatology_with_JFD(self):
            ds = self.ds.copy()

            # Set object attrs required to test the method.
            ds.temporal.dim = "time"
            ds.temporal._mode = "climatology"
            ds.temporal._freq = "season"
            ds.temporal._weighted = "True"
            ds.temporal._season_config = {"dec_mode": "JDF"}
            ds.temporal._time_bounds = ds.time_bnds
            ds.temporal._labeled_time = xr.DataArray(
                name="season",
                data=np.array(
                    [
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 4, 1),
                        cftime.DatetimeGregorian(1, 4, 1),
                        cftime.DatetimeGregorian(1, 4, 1),
                        cftime.DatetimeGregorian(1, 7, 1),
                        cftime.DatetimeGregorian(1, 7, 1),
                        cftime.DatetimeGregorian(1, 7, 1),
                        cftime.DatetimeGregorian(1, 10, 1),
                        cftime.DatetimeGregorian(1, 10, 1),
                        cftime.DatetimeGregorian(1, 10, 1),
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 1, 1),
                    ],
                ),
                coords={"time": ds.time},
                dims=["time"],
                attrs={
                    "axis": "T",
                    "long_name": "time",
                    "standard_name": "time",
                    "bounds": "time_bnds",
                },
            )

            # Compare result of the method against the expected.
            result = ds.temporal._get_weights(ds, "ts")
            expected = np.array(
                [
                    [
                        0.17127072,
                        0.16022099,
                        0.33695652,
                        0.32608696,
                        0.33695652,
                        0.32608696,
                        0.33695652,
                        0.33695652,
                        0.32967033,
                        0.34065934,
                        0.32967033,
                        0.17127072,
                        0.17127072,
                        0.15469613,
                        0.17127072,
                    ]
                ]
            )
            assert np.allclose(result, expected, equal_nan=True)

            _check_each_weight_group_adds_up_to_1(ds, result)

        def test_weights_for_annual_climatology(self):
            ds = self.ds.copy()

            # Set object attrs required to test the method.
            ds.temporal.dim = "time"
            ds.temporal._mode = "climatology"
            ds.temporal._freq = "month"
            ds.temporal._weighted = "True"
            ds.temporal._time_bounds = ds.time_bnds
            ds.temporal._labeled_time = xr.DataArray(
                name="month",
                data=np.array(
                    [
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 2, 1),
                        cftime.DatetimeGregorian(1, 3, 1),
                        cftime.DatetimeGregorian(1, 4, 1),
                        cftime.DatetimeGregorian(1, 5, 1),
                        cftime.DatetimeGregorian(1, 6, 1),
                        cftime.DatetimeGregorian(1, 7, 1),
                        cftime.DatetimeGregorian(1, 8, 1),
                        cftime.DatetimeGregorian(1, 9, 1),
                        cftime.DatetimeGregorian(1, 10, 1),
                        cftime.DatetimeGregorian(1, 11, 1),
                        cftime.DatetimeGregorian(1, 12, 1),
                        cftime.DatetimeGregorian(1, 1, 1),
                        cftime.DatetimeGregorian(1, 2, 1),
                        cftime.DatetimeGregorian(1, 12, 1),
                    ],
                ),
                coords={"time": ds.time},
                attrs={
                    "axis": "T",
                    "long_name": "time",
                    "standard_name": "time",
                    "bounds": "time_bnds",
                },
            )

            # Compare result of the method against the expected.
            result = ds.temporal._get_weights(ds, "ts")
            expected = np.array(
                [
                    [
                        0.5,
                        0.50877193,
                        1.0,
                        1.0,
                        1.0,
                        1.0,
                        1.0,
                        1.0,
                        1.0,
                        1.0,
                        1.0,
                        0.5,
                        0.5,
                        0.49122807,
                        0.5,
                    ]
                ]
            )
            assert np.allclose(result, expected)

            _check_each_weight_group_adds_up_to_1(ds, result)

        def test_weights_for_daily_climatology(self):
            ds = self.ds.copy()

            # Set object attrs required to test the method.
            ds.temporal.dim = "time"
            ds.temporal._mode = "climatology"
            ds.temporal._freq = "day"
            ds.temporal._weighted = "True"
            ds.temporal._time_bounds = ds.time_bnds
            ds.temporal._labeled_time = xr.DataArray(
                name="month_day",
                data=np.array(
                    [
                        cftime.DatetimeGregorian(1, 1, 16),
                        cftime.DatetimeGregorian(1, 2, 15),
                        cftime.DatetimeGregorian(1, 3, 16),
                        cftime.DatetimeGregorian(1, 4, 16),
                        cftime.DatetimeGregorian(1, 5, 6),
                        cftime.DatetimeGregorian(1, 6, 16),
                        cftime.DatetimeGregorian(1, 7, 16),
                        cftime.DatetimeGregorian(1, 8, 16),
                        cftime.DatetimeGregorian(1, 9, 16),
                        cftime.DatetimeGregorian(1, 10, 16),
                        cftime.DatetimeGregorian(1, 11, 16),
                        cftime.DatetimeGregorian(1, 12, 16),
                        cftime.DatetimeGregorian(1, 1, 16),
                        cftime.DatetimeGregorian(1, 2, 15),
                        cftime.DatetimeGregorian(1, 12, 16),
                    ],
                ),
                coords={"time": ds.time},
                attrs={
                    "axis": "T",
                    "long_name": "time",
                    "standard_name": "time",
                    "bounds": "time_bnds",
                },
            )

            # Compare result of the method against the expected.
            result = ds.temporal._get_weights(ds, "ts")
            expected = np.array(
                [
                    0.5,
                    0.50877193,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    1.0,
                    0.5,
                    0.5,
                    0.49122807,
                    0.5,
                ]
            )
            assert np.allclose(result, expected)

            _check_each_weight_group_adds_up_to_1(ds, result)


class Test_Averager:
    # NOTE: This private method is tested because it is more redundant to
    # test these cases for the public methods that call this private method.
    @pytest.fixture(autouse=True)
    def setup(self):
        self.ds = generate_dataset(
            decode_times=True, cf_compliant=False, has_bounds=True
        )

    def test_raises_error_with_incorrect_mode_arg(self):
        with pytest.raises(ValueError):
            self.ds.temporal._averager(
                "ts",
                "unsupported",
                freq="season",
                weighted=True,
                season_config={
                    "dec_mode": "DJF",
                    "drop_incomplete_seasons": False,
                    "custom_seasons": None,
                },
            )

    def test_raises_error_if_freq_arg_is_not_supported_by_operation(self):
        ds = self.ds.copy()

        with pytest.raises(ValueError):
            ds.temporal._averager(
                "ts",
                "group_average",
                freq="unsupported",
                weighted=True,
                season_config={
                    "dec_mode": "DJF",
                    "drop_incomplete_seasons": False,
                    "custom_seasons": None,
                },
            )
        with pytest.raises(ValueError):
            ds.temporal._averager(
                "ts",
                "climatology",
                freq="unsupported",
                weighted=True,
                season_config={
                    "dec_mode": "DJF",
                    "drop_incomplete_seasons": False,
                    "custom_seasons": None,
                },
            )
        with pytest.raises(ValueError):
            ds.temporal._averager(
                "ts",
                "departures",
                freq="unsupported",
                weighted=True,
                season_config={
                    "dec_mode": "DJF",
                    "drop_incomplete_seasons": False,
                    "custom_seasons": None,
                },
            )

    def test_raises_error_if_season_config_key_is_not_supported(self):
        with pytest.raises(KeyError):
            self.ds.temporal._averager(
                "ts",
                "climatology",
                freq="season",
                weighted=True,
                season_config={
                    "not_supported": "invalid",
                },
            )

    def test_raises_error_if_december_mode_is_not_supported(self):
        with pytest.raises(ValueError):
            self.ds.temporal._averager(
                "ts",
                "climatology",
                freq="season",
                weighted=True,
                season_config={
                    "dec_mode": "unsupported",
                    "drop_incomplete_seasons": False,
                    "custom_seasons": None,
                },
            )


class TestContainsDatetimeLikeObjects:
    def test_returns_false_dataarray_contains_no_datetime_like_objects(self):
        time = xr.DataArray(
            data=np.array([1.0], dtype="float64"),
            dims=["time"],
            attrs={"calendar": "standard", "units": "days since 1850-01-01"},
        )

        assert not _contains_datetime_like_objects(time)

    def test_returns_true_if_dataarray_contains_np_datetime64(self):
        time = xr.DataArray(
            data=np.array(["2000-01-01T12:00:00.000000000"], dtype="datetime64[ns]"),
            dims=["time"],
            attrs={"calendar": "standard", "units": "days since 1850-01-01"},
        )

        assert _contains_datetime_like_objects(time)

    def test_returns_true_if_dataarray_contains_np_timedelta64(self):
        time = xr.DataArray(
            data=np.array([86400000000000], dtype="timedelta64[ns]"),
            dims=["time"],
            attrs={"calendar": "standard", "units": "days since 1850-01-01"},
        )

        assert _contains_datetime_like_objects(time)

    def test_returns_true_if_dataarray_contains_cftime_datetime(self):
        time = xr.DataArray(
            data=np.array(
                [
                    cftime.DatetimeGregorian(2000, 1, 1),
                ],
                dtype="object",
            ),
            dims=["time"],
            attrs={"calendar": "standard", "units": "days since 1850-01-01"},
        )

        assert _contains_datetime_like_objects(time)


class TestGetDatetimeLikeType:
    def test_raises_error_if_dataarray_contains_no_datatime_like_objects(self):
        time = xr.DataArray(
            data=np.array([1.0], dtype="float64"),
            dims=["time"],
            attrs={"calendar": "standard", "units": "days since 1850-01-01"},
        )

        with pytest.raises(TypeError):
            assert _get_datetime_like_type(time)

    def test_returns_np_datetime64(self):
        time = xr.DataArray(
            data=np.array(["2000-01-01T12:00:00.000000000"], dtype="datetime64[ns]"),
            dims=["time"],
            attrs={"calendar": "standard", "units": "days since 1850-01-01"},
        )

        assert _get_datetime_like_type(time) == np.datetime64

    def test_returns_np_timedelta64(self):
        time = xr.DataArray(
            data=np.array([86400000000000], dtype="timedelta64[ns]"),
            dims=["time"],
            attrs={"calendar": "standard", "units": "days since 1850-01-01"},
        )

        assert _get_datetime_like_type(time) == np.timedelta64

    def test_returns_cftime_datetime(self):
        time = xr.DataArray(
            data=np.array(
                [
                    cftime.datetime(2000, 1, 1),
                ],
                dtype="object",
            ),
            dims=["time"],
            attrs={"calendar": "standard", "units": "days since 1850-01-01"},
        )

        assert _get_datetime_like_type(time) == cftime.datetime

        time = xr.DataArray(
            data=np.array(
                [
                    cftime.DatetimeGregorian(2000, 1, 1),
                ],
                dtype="object",
            ),
            dims=["time"],
            attrs={"calendar": "standard", "units": "days since 1850-01-01"},
        )

        assert _get_datetime_like_type(time) == cftime.datetime


class TestInferFreq:
    def test_infers_hourly_frequency(self):
        times = xr.DataArray(pd.date_range("2000-01-01", periods=5, freq="h"))
        freq = _infer_freq(times)

        assert freq == "hour"

    def test_infers_daily_frequency(self):
        times = xr.DataArray(pd.date_range("2000-01-01", periods=5, freq="D"))
        freq = _infer_freq(times)

        assert freq == "day"

    def test_infers_monthly_frequency(self):
        times = xr.DataArray(pd.date_range("2000-01-01", periods=5, freq="MS"))
        freq = _infer_freq(times)

        assert freq == "month"

    def test_infers_yearly_frequency(self):
        times = xr.DataArray(pd.date_range("2000-01-01", periods=5, freq="YS"))
        freq = _infer_freq(times)

        assert freq == "year"

    def test_handles_irregular_intervals(self):
        # 1 day, 1 day, 30 days, 365 days: median is 15.5 days, so "day"
        times = xr.DataArray(
            pd.to_datetime(
                [
                    "2000-01-01",
                    "2000-01-02",
                    "2000-01-03",
                    "2000-02-02",
                    "2001-02-02",
                ]
            )
        )
        freq = _infer_freq(times)

        assert freq == "day"

    def test_handles_irregular_subdaily_gap(self):
        # All intervals are 1 day except one is less than 24 hours.
        # 1 day, 1 day, 12 hours, 1 day: median is 1 day, so "day"
        times = xr.DataArray(
            pd.to_datetime(
                [
                    "2000-01-01T00:00:00",
                    "2000-01-02T00:00:00",  # 1 day gap
                    "2000-01-03T00:00:00",  # 1 day gap
                    "2000-01-03T12:00:00",  # 12 hour gap
                    "2000-01-04T12:00:00",  # 1 day gap
                ]
            )
        )
        freq = _infer_freq(times)
        assert freq == "day"

    def test_handles_cftime_datetime(self):
        import datetime

        times = xr.DataArray(
            [
                cftime.DatetimeGregorian(2000, 1, 1) + datetime.timedelta(days=i * 30)
                for i in range(5)
            ]
        )
        freq = _infer_freq(times)

        assert freq == "month"
