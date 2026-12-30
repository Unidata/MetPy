# Copyright (c) 2018 MetPy Developers.
# Distributed under the terms of the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause
"""Tools for interpolating to a vertical slice/cross section through data."""

import numpy as np
import xarray as xr

from ..package_tools import Exporter
from ..units import is_quantity
from ..xarray import check_axis

exporter = Exporter(globals())


@exporter.export
def interpolate_to_slice(data, points, interp_type='linear'):
    r"""Obtain an interpolated slice through data using xarray.

    Utilizing the interpolation functionality in xarray, this function
    takes a slice of the given data (currently only regular grids are supported), which is
    given as an `xarray.DataArray` so that we can utilize its coordinate metadata.

    Parameters
    ----------
    data: `xarray.DataArray` or `xarray.Dataset`
        Three- (or higher) dimensional field(s) to interpolate. The DataArray (or each
        DataArray in the Dataset) must have been parsed by MetPy and include both an x and
        y coordinate dimension.
    points: (N, 2) array-like
        A list of x, y points in the data projection at which to interpolate the data
    interp_type: str, optional
        The interpolation method, either 'linear' or 'nearest' (see
        `xarray.DataArray.interp()` for details). Defaults to 'linear'.

    Returns
    -------
    `xarray.DataArray` or `xarray.Dataset`
        The interpolated slice of data, with new index dimension of size N.

    See Also
    --------
    cross_section

    """
    try:
        x, y = data.metpy.coordinates('x', 'y')
    except AttributeError:
        raise ValueError('Required coordinate information not available. Verify that '
                         'your data has been parsed by MetPy with proper x and y '
                         'dimension coordinates.') from None

    need_quantify = is_quantity(data.data)
    data = data.metpy.dequantify()
    data_sliced = data.interp({
        x.name: xr.DataArray(points[:, 0], dims='index', attrs=x.attrs),
        y.name: xr.DataArray(points[:, 1], dims='index', attrs=y.attrs)
    }, method=interp_type)
    data_sliced.coords['index'] = range(len(points))

    return data_sliced.metpy.quantify() if need_quantify else data_sliced


@exporter.export
def geodesic(crs, start, end, steps):
    r"""Construct a geodesic path between two points.

    This function acts as a wrapper for the geodesic construction available in ``pyproj``.

    Parameters
    ----------
    crs: `pyproj.crs.CRS`
        PyProj Coordinate Reference System to use for the output
    start: (2, ) array-like
        A latitude-longitude pair designating the start point of the geodesic (units are
        degrees north and degrees east).
    end: (2, ) array-like
        A latitude-longitude pair designating the end point of the geodesic (units are degrees
        north and degrees east).
    steps: int, optional
        The number of points along the geodesic between the start and the end point
        (including the end points).

    Returns
    -------
    `numpy.ndarray`
        The list of x, y points in the given CRS of length `steps` along the geodesic.

    See Also
    --------
    cross_section

    """
    from pyproj import Proj

    g = crs.get_geod()
    p = Proj(crs)

    # Geod.npts only gives points *in between* the start and end, and we want to include
    # the endpoints.
    geodesic = np.concatenate([
        np.array(start[::-1])[None],
        np.array(g.npts(start[1], start[0], end[1], end[0], steps - 2)),
        np.array(end[::-1])[None]
    ]).transpose()
    return np.stack(p(geodesic[0], geodesic[1], inverse=False, radians=False), axis=-1)


@exporter.export
def cross_section(data, start, end, steps=None, interp_type='linear', path_type='geodesic'):
    r"""Obtain an interpolated cross-sectional slice through gridded data.

    Utilizing the interpolation functionality in xarray, this function takes a vertical
    cross-sectional slice along either a geodesic or a straight line in the data's
    projection x/y coordinates through the given data on a regular grid, which is given as
    an `xarray.DataArray` so that we can utilize its coordinate and projection metadata.

    Parameters
    ----------
    data: `xarray.DataArray` or `xarray.Dataset`
        Three- (or higher) dimensional field(s) to interpolate. The DataArray (or each
        DataArray in the Dataset) must have been parsed by MetPy and include both an x and
        y coordinate dimension. When ``path_type='geodesic'``, the added `crs` coordinate
        is also required.
    start: (2, ) array-like
        A pair designating the start point of the cross section. For
        ``path_type='geodesic'`` (the default), this is a latitude-longitude pair (units
        are degrees north and degrees east). For ``path_type='linear'``, this is an x-y
        pair in the same coordinates and units as the data's x and y coordinates (i.e.,
        matching the values of ``data.metpy.x`` and ``data.metpy.y``). Pass plain numeric
        magnitudes in those units; no automatic Pint conversion is performed.
    end: (2, ) array-like
        A pair designating the end point of the cross section, using the same convention
        as ``start`` for the chosen ``path_type``.
    steps: int, optional
        The number of points along the path between the start and the end point
        (including the end points) to use in the cross section. For
        ``path_type='geodesic'``, defaults to 100. For ``path_type='linear'``, defaults
        to the maximum of the number of x and y coordinate values spanned by the path.
        Inferred counts are at least 2 when ``start`` and ``end`` differ, and fall back
        to 100 when the path spans no x or y coordinate values (e.g., an off-grid path).
    interp_type: str, optional
        The interpolation method, either 'linear' or 'nearest' (see
        `xarray.DataArray.interp()` for details). Defaults to 'linear'.
    path_type: str, optional
        The type of path to construct through the data, either 'geodesic' to follow a
        geodesic between latitude-longitude start and end points, or 'linear' to follow a
        straight line in the projection x/y coordinates. Defaults to 'geodesic'.

    Returns
    -------
    `xarray.DataArray` or `xarray.Dataset`
        The interpolated cross section, with new index dimension along the cross-section.

    See Also
    --------
    interpolate_to_slice, geodesic

    """
    if path_type not in ('geodesic', 'linear'):
        raise ValueError(f"Invalid path_type '{path_type}'. Valid options are 'geodesic' "
                         "and 'linear'.")

    if isinstance(data, xr.Dataset):
        # Recursively apply to dataset
        return data.map(cross_section, True, (start, end), steps=steps,
                        interp_type=interp_type, path_type=path_type)
    elif data.ndim == 0:
        # This has no dimensions, so it is likely a projection variable. In any case, there
        # are no data here to take the cross section with. Therefore, do nothing.
        return data
    else:

        # Get the coordinates
        try:
            x = data.metpy.x
            y = data.metpy.y
        except AttributeError:
            raise ValueError('Data missing required coordinate information. Verify that '
                             'your data have been parsed by MetPy with proper x and y '
                             'dimension coordinates'
                             + (' and added crs coordinate of the correct projection for '
                                'each variable.' if path_type == 'geodesic' else '.')
                             ) from None

        if path_type == 'linear':
            points_cross = _linear_path(x, y, start, end, steps)
        else:
            # Get the projection
            try:
                crs_data = data.metpy.pyproj_crs
            except AttributeError:
                raise ValueError('Data missing required coordinate information. Verify '
                                 'that your data have been parsed by MetPy with proper x '
                                 'and y dimension coordinates and added crs coordinate '
                                 'of the correct projection for each variable.') from None

            # Get the geodesic
            if steps is None:
                steps = 100
            points_cross = geodesic(crs_data, start, end, steps)

            # Patch points_cross to match the longitude range, whether [0, 360) or (-180, 180]
            if check_axis(x, 'longitude') and (x > 180).any():
                points_cross[points_cross[:, 0] < 0, 0] += 360.

        # Return the interpolated data
        return interpolate_to_slice(data, points_cross, interp_type=interp_type)


def _linear_path(x, y, start, end, steps):
    """Construct a straight path through projection x/y coordinates.

    Parameters
    ----------
    x: `xarray.DataArray`
        The x coordinate variable of the data.
    y: `xarray.DataArray`
        The y coordinate variable of the data.
    start: (2, ) array-like
        The (x, y) start point of the path, in the coordinates of ``x`` and ``y``.
    end: (2, ) array-like
        The (x, y) end point of the path, in the coordinates of ``x`` and ``y``.
    steps: int or None
        The number of points along the path. If None, the maximum of the number of x and y
        coordinate values spanned by the path is used, clamped to at least 2 for distinct
        endpoints and falling back to 100 if no grid coordinate values are spanned.

    Returns
    -------
    `numpy.ndarray`
        The (steps, 2) array of x, y points along the path.

    """
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    if start.shape != (2,) or end.shape != (2,):
        raise ValueError('start and end must each be a two-element (x, y) pair when '
                         "using path_type='linear'.")

    if steps is None:
        steps = max(_count_in_range(x.values, start[0], end[0]),
                    _count_in_range(y.values, start[1], end[1]))
        if steps < 1:
            # Path spans no grid points, so fall back to the default number of steps
            steps = 100
        elif steps < 2 and np.any(start != end):
            # Distinct endpoints need at least the start and end samples
            steps = 2

    x_target = np.linspace(start[0], end[0], steps)
    y_target = np.linspace(start[1], end[1], steps)
    return np.stack([x_target, y_target], axis=1)


def _count_in_range(values, start, end):
    """Count coordinate values within the closed interval between start and end."""
    low, high = min(start, end), max(start, end)
    return int(np.count_nonzero((values >= low) & (values <= high)))
