
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import struct
import time
import warnings
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pygam import LinearGAM, l, s
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, Point
from shapely.ops import nearest_points
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig')


def normalize(name):
    return str(name).strip().lower().replace('_', '').replace(' ', '')


def prepare_features(frame, angle_mode='cyclic'):
    result = frame.copy()
    angular = [c for c in result if normalize(c) in {'aspect', 'aspect100', 'faultstrike', 'newfaultstrike'}]
    if angle_mode == 'cyclic':
        for col in angular:
            values = result.pop(col)

            flat = (values == -1) if normalize(col).startswith('aspect') else pd.Series(False, index=values.index)
            if ((~flat) & values.notna() & ((values < 0) | (values > 360))).any():
                raise ValueError(f'{col} contains a direction angle outside the range of 0 to 360 degrees.')
            rad = np.deg2rad(values)
            result[col + '_sin'] = np.where(flat, 0., np.sin(rad))
            result[col + '_cos'] = np.where(flat, 0., np.cos(rad))
    return result, angular


def read_data(path, sheet, angle_mode):
    book = pd.ExcelFile(path)
    sheet_name = book.sheet_names[0] if sheet is None else sheet
    raw = pd.read_excel(book, sheet_name=sheet_name)
    book.close()
    keys = [normalize(c) for c in raw]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate column names found after normalization.')
    names = dict(zip(keys, raw.columns))
    required = ['vertical', 'pointx', 'pointy']
    if any(k not in names for k in required):
        raise ValueError(f'Missing a target or coordinate column. Available columns: {list(raw.columns)}')
    target, lon, lat = [names[k] for k in required]
    # Exclude Verr (measurement error in the observed offset) from the predictors if present.
    excluded = [c for c in raw if normalize(c) in {'vertical', 'pointx', 'pointy', 'verr'}]
    features = [c for c in raw if c not in excluded]
    numeric = raw.apply(pd.to_numeric, errors='raise').astype(float)
    if not np.isfinite(numeric[[target, lon, lat]].to_numpy()).all():
        raise ValueError('The target or coordinates contain missing or infinite values. Check the input worksheet.')
    if not numeric[lon].between(-180, 180).all() or not numeric[lat].between(-90, 90).all():
        raise ValueError('Longitude and latitude must be in decimal degrees.')
    if len(raw) < 30 or numeric[target].nunique() < 2:
        raise ValueError('Too few observations or insufficient variation in the target.')
    original_X = numeric[features].replace([np.inf, -np.inf], np.nan)
    X, angular = prepare_features(original_X, angle_mode)
    coords = numeric[[lon, lat]]
    coordinate_groups = pd.factorize(pd.MultiIndex.from_frame(coords))[0]
    audit = {
        'input_path': str(path.resolve()), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'sheet': sheet_name, 'rows': len(raw), 'target': target,
        'original_features': features, 'original_feature_count': len(features),
        'excluded_columns': excluded, 'encoded_input_columns': list(X),
        'direction_columns': angular, 'angle_encoding': angle_mode,
        'missing_per_feature': original_X.isna().sum().astype(int).to_dict(),
        'constant_original_features': [c for c in features if original_X[c].nunique() <= 1],
        'lithology_counts': {c: {str(k): int(v) for k, v in raw[c].value_counts(dropna=False).items()}
                             for c in features if normalize(c) == 'lith'},
        'exact_duplicate_rows_retained': int(raw.duplicated().sum()),
        'duplicate_coordinate_rows_retained': int(coords.duplicated().sum()),
        'unique_coordinates': int(len(np.unique(coordinate_groups))),
        'target_summary_m': numeric[target].describe().to_dict(),
        'coordinate_crs_assumption': 'EPSG:4326',
    }
    return X, numeric[target], coords, coordinate_groups, audit


def make_model(X):
    categorical = [c for c in X if normalize(c) == 'lith']
    continuous = [c for c in X if c not in categorical]
    transforms = [('numeric', SimpleImputer(strategy='median', keep_empty_features=True), continuous)]
    if categorical:
        transforms.append(('category', Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent', keep_empty_features=True)),
            ('encode', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)),
        ]), categorical))
    return Pipeline([
        ('prepare', ColumnTransformer(transforms, verbose_feature_names_out=False)),
        ('nonconstant', VarianceThreshold(threshold=0.0)),
        ('scale', StandardScaler()),
        ('ols', LinearRegression(fit_intercept=True)),
    ])


def scores(y, prediction):
    return {'n': len(y), 'r2': float(r2_score(y, prediction)),
            'rmse_m': float(np.sqrt(mean_squared_error(y, prediction))),
            'mae_m': float(mean_absolute_error(y, prediction)),
            'bias_m': float(np.mean(np.asarray(prediction) - np.asarray(y)))}

def coordinates_and_grid(coords, event, cc_datum, block_km):
    """Matches the corrected-coordinate grid in fault_segment_cv.py exactly."""
    lonlat = coords.to_numpy().copy()
    if event == 'CC' and cc_datum == 'TWD67':
        east, north = Transformer.from_crs(3821, 3828, always_xy=True).transform(*lonlat.T)
        east97 = east + 807.8 + .00001549 * east + .000006521 * north
        north97 = north - 248.6 + .00001549 * north + .000006521 * east
        lonlat = np.column_stack(Transformer.from_crs(3826, 4326, always_xy=True).transform(east97, north97))
    epsg = 32651 if event == 'CC' else 32648
    xy = np.column_stack(Transformer.from_crs(4326, epsg, always_xy=True).transform(*lonlat.T))
    cells = np.floor(xy / (block_km * 1000)).astype(int)
    groups = pd.factorize(pd.MultiIndex.from_arrays(cells.T))[0]
    return lonlat, xy, cells, groups, epsg


def fit_preprocessor(X):
    """Train-only imputation and term choice. Constants have no estimable effect."""
    state = {'specs': [], 'dropped_constants': []}
    for col in X:
        values = X[col].to_numpy(dtype=float)
        key = normalize(col)
        angular = key in {'aspect', 'aspect100', 'faultstrike', 'newfaultstrike'}
        valid = np.isfinite(values)
        if angular:
            valid &= values != -1
            if np.any(valid & ((values < 0) | (values > 360))):
                raise ValueError(f'Invalid angle in {col}')
        if not valid.any() or np.unique(values[valid]).size <= 1:
            state['dropped_constants'].append(col)
            continue
        median = float(np.median(values[valid]))
        spec = {'column': col, 'fill': median, 'kind': 'smooth'}
        if key == 'lith':
            if not set(values[valid]).issubset({1., 2.}):
                raise ValueError('Lith must use the predeclared classes 1 and 2.')
            spec.update(kind='binary', fill=float(pd.Series(values[valid]).mode().iloc[0]))
        elif angular:
            r = np.deg2rad(values[valid])
            spec.update(kind='cyclic', fill=float(np.rad2deg(np.arctan2(np.mean(np.sin(r)), np.mean(np.cos(r)))) % 360))
            # A flat-aspect sentinel is not a direction. Current datasets have none.
            spec['flat_mask'] = key.startswith('aspect') and bool(np.any(values == -1))
        elif np.unique(values[valid]).size <= 3:
            spec.update(kind='linear', center=float(np.mean(values[valid])), scale=float(np.std(values[valid])))
        state['specs'].append(spec)
    if not state['specs']:
        raise ValueError('No varying predictors in this training fold.')
    return state


def transform(X, state):
    arrays, term_specs = [], []
    for spec in state['specs']:
        values = X[spec['column']].to_numpy(dtype=float).copy()
        values[~np.isfinite(values)] = spec['fill']
        kind = spec['kind']
        by = None
        if kind == 'binary':
            if not set(values).issubset({1., 2.}):
                raise ValueError('Unexpected lithology label')
            values = (values == 2).astype(float)
        elif kind == 'linear':
            values = (values - spec['center']) / spec['scale']
        elif kind == 'cyclic':
            flat = values == -1
            if flat.any() and not spec.get('flat_mask'):
                raise ValueError('Test-only flat aspect requires an explicit missing-direction strategy.')
            values[flat] = 0
            values %= 360
            if spec.get('flat_mask'):
                by = len(arrays)
                arrays.append((~flat).astype(float))
                term_specs.append({'feature': by, 'kind': 'linear', 'column': spec['column'] + '_has_direction'})
        index = len(arrays)
        arrays.append(values)
        term_specs.append({'feature': index, 'kind': kind, 'by': by, 'column': spec['column']})
    return np.column_stack(arrays), term_specs


def fit_gam(X, y, n_splines, lam):
    state = fit_preprocessor(X)
    data, spec_list = transform(X, state)
    terms = None
    for spec in spec_list:
        j = spec['feature']
        if spec['kind'] in ('linear', 'binary'):
            term = l(j, lam=0.)
        elif spec['kind'] == 'cyclic':
            term = s(j, n_splines=n_splines, spline_order=3, lam=lam,
                     basis='cp', edge_knots=[0., 360.], by=spec.get('by'))
        else:
            term = s(j, n_splines=n_splines, spline_order=3, lam=lam)
        terms = term if terms is None else terms + term
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        model = LinearGAM(terms, max_iter=200, tol=1e-5).fit(data, y)
    if not np.isfinite(model.coef_).all() or model.logs_['diffs'][-1] > model.tol:
        raise RuntimeError('GAM failed to converge to finite coefficients')
    return {'model': model, 'preprocessor': state, 'term_specs': spec_list,
            'n_splines': int(n_splines), 'lam': float(lam),
            'warnings': sorted(set(str(w.message) for w in captured))}


def predict(bundle, X):
    prediction = bundle['model'].predict(transform(X, bundle['preprocessor'])[0])
    if not np.isfinite(prediction).all():
        raise RuntimeError('Nonfinite GAM predictions')
    return prediction


def tune_gam(X, y, groups, args, folder, label):
    """Minimize pooled inner OOF MSE, never training GCV or outer test error."""
    inner = list(GroupKFold(n_splits=args.inner_folds).split(X, y, groups))
    inner_ids = np.zeros(len(X), dtype=int)
    for k, (tr, va) in enumerate(inner, 1):
        assert not set(groups[tr]) & set(groups[va])
        inner_ids[va] = k
    write_csv(pd.DataFrame({'excel_row': X.index.to_numpy() + 2, 'inner_fold': inner_ids,
                           'grid_block': groups}), folder / f'{label}_inner_assignments.csv')
    rows = []
    for ns, lam in itertools.product(args.n_splines, args.lambdas):
        prediction = np.full(len(X), np.nan)
        edf = []
        for tr, va in inner:
            bundle = fit_gam(X.iloc[tr], y.iloc[tr], ns, lam)
            prediction[va] = predict(bundle, X.iloc[va])
            edf.append(float(bundle['model'].statistics_['edof']))
        rows.append({'n_splines': ns, 'lam': lam, 'inner_rmse_m': float(np.sqrt(np.mean((prediction-y.to_numpy())**2))),
                     'mean_inner_edof': float(np.mean(edf))})
    table = pd.DataFrame(rows).sort_values(['inner_rmse_m', 'n_splines', 'lam'], ascending=[True, True, False])
    write_csv(table, folder / f'{label}_tuning.csv')
    best = table.iloc[0]
    bundle = fit_gam(X, y, int(best.n_splines), float(best.lam))
    details = {'n_splines': int(best.n_splines), 'lam': float(best.lam),
               'inner_rmse_m': float(best.inner_rmse_m), 'edof': float(bundle['model'].statistics_['edof']),
               'dropped_constants': bundle['preprocessor']['dropped_constants'],
               'term_specs': bundle['term_specs'], 'warnings': bundle['warnings'],
               'convergence_diff': float(bundle['model'].logs_['diffs'][-1])}
    write_json(folder / f'{label}_model_details.json', details)
    joblib.dump(bundle, folder / f'{label}_model.joblib')
    print(f'{label}: splines={int(best.n_splines)}, lambda={best.lam:g}, inner RMSE={best.inner_rmse_m:.3f}', flush=True)
    return bundle, details

RF_GRID = {
    'model__n_estimators': [200, 400],
    'model__max_depth': [3, 6, None],
    'model__min_samples_leaf': [2, 5, 10],
    'model__max_features': [.7, 1.],
}
XGB_GRID = {
    'model__n_estimators': [150, 400],
    'model__learning_rate': [.03, .1],
    'model__max_depth': [2, 3, 5],
    'model__min_child_weight': [1., 5.],
    'model__colsample_bytree': [.7, 1.],
}

def sum_squared_error(y, prediction):
    return float(np.sum((np.asarray(y)-np.asarray(prediction))**2))


def make_pipeline(model, seed):
    if model == 'RF':
        reg = RandomForestRegressor(criterion='squared_error', bootstrap=True, random_state=seed, n_jobs=1)
    elif model == 'XGBoost':
        reg = XGBRegressor(objective='reg:squarederror', tree_method='hist',
                           subsample=.8, reg_lambda=1., reg_alpha=0., gamma=0.,
                           random_state=seed, n_jobs=1, verbosity=0)
    else:
        raise ValueError(model)
    return Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                     ('nonconstant', VarianceThreshold()), ('model', reg)])


def tune_tree(model, X, y, groups, args, folder, label):
    begin = time.perf_counter()
    grid = RF_GRID if model == 'RF' else XGB_GRID
    inner = list(GroupKFold(n_splits=4).split(X, y, groups))
    inner_ids = np.zeros(len(X), int)
    for k, (tr, va) in enumerate(inner, 1):
        assert not set(groups[tr]) & set(groups[va])
        inner_ids[va] = k
    write_csv(pd.DataFrame({'excel_row': X.index.to_numpy()+2, 'grid_block': groups,
                           'inner_fold': inner_ids}), folder/f'{label}_inner_assignments.csv')
    print(f'{model} {label}: searching all {len(ParameterGrid(grid))} combinations x 4 inner folds', flush=True)
    # Sum-of-squared-error scoring makes the ranking identical to pooled OOF RMSE,
    # even when inner folds have different sizes. A mean of fold RMSEs would not.
    search = GridSearchCV(make_pipeline(model, args.seed), grid,
                          scoring=make_scorer(sum_squared_error, greater_is_better=False),
                          cv=inner, refit=True, n_jobs=args.jobs, error_score='raise',
                          return_train_score=False)
    with joblib.parallel_backend('threading', n_jobs=args.jobs):
        search.fit(X, y)
    results = pd.DataFrame(search.cv_results_)
    split_columns = [f'split{k}_test_score' for k in range(4)]
    results['inner_pooled_rmse_m'] = np.sqrt(-results[split_columns].sum(axis=1)/len(y))
    results['candidate_id'] = np.arange(len(results))
    write_csv(results.sort_values(['rank_test_score','candidate_id']), folder/f'{label}_grid_search.csv')
    selected = results.iloc[search.best_index_]
    pipeline = search.best_estimator_
    kept = pipeline.named_steps['nonconstant'].get_support()
    details = {'parameters': search.best_params_, 'candidate_count': len(results),
               'inner_pooled_rmse_m': float(selected.inner_pooled_rmse_m),
               'n_train': len(y), 'training_grid_cells': int(len(np.unique(groups))),
               'dropped_constant_encoded_features': list(X.columns[~kept]),
               'elapsed_seconds': time.perf_counter()-begin,
               'selection': 'minimum pooled inner OOF RMSE', 'early_stopping': False}
    write_json(folder/f'{label}_selected.json', details)
    joblib.dump(pipeline, folder/f'{label}_model.joblib', compress=3)
    if model == 'XGBoost':
        pipeline.named_steps['model'].save_model(folder/f'{label}_booster.ubj')
    print(f'{model} {label}: inner RMSE={details["inner_pooled_rmse_m"]:.3f}; {search.best_params_}; {details["elapsed_seconds"]:.1f}s', flush=True)
    return pipeline, details

CC_NAMES = ['Chushan', 'Tsaotun', 'Fengyuan', 'Shihkang-Shuangchi']
# Approximate map anchors, south to north: Tachienshan transition,
# Taiping transfer, and the turn into the Shihkang-Shuangchi zone.
CC_ANCHORS = [(120.70363, 23.717995), (120.735588, 24.129364), (120.75323, 24.270008)]
WC_NAMES = ['BCF southwest of Xiaoyudong', 'BCF Xiaoyudong-Gaochuan',
            'BCF northeast of Gaochuan', 'Pengguan fault', 'Xiaoyudong cross fault']
WC_CUTS_KM = (45., 100.)
WC_SOURCE_URL = 'https://doi.org/10.1016/j.epsl.2009.07.017'
CC_SOURCE_URL = 'https://doi.org/10.1016/j.jseaes.2006.07.024'

def project(lonlat, epsg):
    trans = Transformer.from_crs(4326, epsg, always_xy=True)
    return np.column_stack(trans.transform(lonlat[:, 0], lonlat[:, 1]))


def cc_to_wgs84(lonlat, datum):
    if datum == 'WGS84':
        return lonlat
    east, north = Transformer.from_crs(3821, 3828, always_xy=True).transform(*lonlat.T)
    # Approximate TWD67/TWD97 TM2 conversion from the land survey technical note.
    east97 = east + 807.8 + .00001549 * east + .000006521 * north
    north97 = north - 248.6 + .00001549 * north + .000006521 * east
    return np.column_stack(Transformer.from_crs(3826, 4326, always_xy=True).transform(east97, north97))


def read_cc_trace(path):
    # The project KML is encoded in UTF-16 despite declaring UTF-8.
    data = path.read_bytes()
    root = ET.fromstring(data.decode('utf-16') if data[:2] in (b'\xff\xfe', b'\xfe\xff') else data)
    lines = []
    # Preserve the exact labels used by the source KML.
    fault_names = {
        '\u8eca\u7c60\u57d4\u65b7\u5c64',  # Chelungpu Fault
        '\u5927\u5c16\u5c71\u65b7\u5c64',  # Tachienshan Fault
    }
    for mark in root.findall('.//{*}Placemark'):
        if mark.findtext('{*}name') not in fault_names:
            continue
        for entry in mark.findall('.//{*}LineString/{*}coordinates'):
            coords = np.array([[float(v) for v in token.split(',')[:2]] for token in entry.text.split()])
            if len(coords) >= 2:
                lines.append(LineString(project(coords, 32651)))
    if not lines:
        raise ValueError('CC KML contains no named Chelungpu/Tachienshan polylines.')
    return {'Chelungpu and Tachienshan': MultiLineString(lines)}


def cc_assign(lonlat, path):
    traces = read_cc_trace(path)
    trace = next(iter(traces.values()))
    projected = project(lonlat, 32651)
    snapped = [nearest_points(Point(p), trace)[1] for p in projected]
    snapped_xy = np.array([[p.x, p.y] for p in snapped])
    inverse = Transformer.from_crs(32651, 4326, always_xy=True)
    lon, lat = inverse.transform(snapped_xy[:, 0], snapped_xy[:, 1])
    bounds = np.array(CC_ANCHORS)[:, 1]
    dist = np.linalg.norm(snapped_xy - projected, axis=1)
    offset_deg = np.abs(lat[:, None] - bounds)
    return pd.DataFrame({
        'segment': np.array(CC_NAMES)[np.digitize(lat, bounds)],
        'mapped_point_lon_wgs84': lonlat[:, 0], 'mapped_point_lat_wgs84': lonlat[:, 1],
        'trace_lon': lon, 'trace_lat': lat, 'distance_to_trace_m': dist,
        'near_boundary_0p005_deg': (offset_deg <= .005).any(axis=1),
    }), traces


def read_wc_trace(path):
    """Read the project's WGS84 2-D PolyLine shapefile and named DBF branches."""
    binary = path.read_bytes()
    dbf = path.with_suffix('.dbf').read_bytes()
    n, start, size = struct.unpack_from('<IHH', dbf, 4)
    fields, field_position = {}, 1
    for offset in range(32, start - 1, 32):
        name = dbf[offset:offset + 11].split(b'\0')[0].decode('gbk')
        width = dbf[offset + 16]
        fields[name] = slice(field_position, field_position + width)
        field_position += width
    # Match the source DBF labels to the branch codes used in the survey.
    branches = {
        '\u5317\u5ddd\u5730\u8868\u7834\u88c2\u5e26': 'BCF',  # Beichuan surface rupture zone
        '\u6c49\u65fa\u5730\u8868\u7834\u88c2\u5e26': 'PGF',  # Hanwang surface rupture zone (Pengguan branch)
        '\u5c0f\u9c7c\u6d1e\u5730\u8868\u7834\u88c2\u5e26': 'XYD',  # Xiaoyudong surface rupture zone
    }
    lines = defaultdict(list)
    offset = 100
    for i in range(n):
        _, words = struct.unpack_from('>2i', binary, offset)
        rec = binary[offset + 8:offset + 8 + 2 * words]
        offset += 8 + 2 * words
        row = dbf[start + i * size:start + (i + 1) * size]
        branch = branches.get(row[fields['FAU_NAME']].strip().decode('gbk'))
        if branch is None or len(rec) < 44:
            continue
        if struct.unpack_from('<i', rec)[0] != 3:
            raise ValueError('WC trace input must be a 2-D PolyLine shapefile.')
        parts, points = struct.unpack_from('<2i', rec, 36)
        indices = (*struct.unpack_from(f'<{parts}i', rec, 44), points)
        coords = np.frombuffer(rec, dtype='<f8', count=2 * points, offset=44 + 4 * parts).reshape(-1, 2)
        for first, last in zip(indices, indices[1:]):
            lines[branch].append(LineString(project(coords[first:last], 32648)))
    if set(lines) != {'BCF', 'PGF', 'XYD'}:
        raise ValueError('Missing a named WC rupture branch.')
    return {name: MultiLineString(parts) for name, parts in lines.items()}


def wc_assign(coords, survey_path, trace_path):
    survey = pd.read_excel(survey_path, engine='openpyxl')
    if len(survey) != 254 or list(survey.columns[4:6]) != ['Latitude', 'Longitude']:
        raise ValueError('WC survey transcription does not match the expected source structure.')
    survey['survey_row'] = np.arange(2, len(survey) + 2)
    survey['branch'] = np.repeat(['BCF', 'PGF', 'XYD'], [142, 41, 71])
    survey['along_rupture_km_raw'] = survey.iloc[:, 6]
    km = survey['along_rupture_km_raw']
    groups = np.array(WC_NAMES, dtype=object)[np.digitize(km, WC_CUTS_KM)]
    groups[survey.branch == 'PGF'] = WC_NAMES[3]
    groups[survey.branch == 'XYD'] = WC_NAMES[4]
    # One transcription has 14.162 km between 140.267 and 141.243 km,
    # at 104.47468 E, 31.84335 N. Its position places it in the NE BCF group.
    issue = (survey.Longitude.round(5) == 104.47468) & (survey.Latitude.round(5) == 31.84335) & (km == 14.162)
    groups[issue] = WC_NAMES[2]
    survey['segment'] = groups
    survey['source_chainage_anomaly'] = issue
    survey['join_lon'] = survey.Longitude.round(5)
    survey['join_lat'] = survey.Latitude.round(5)
    keys = ['join_lon', 'join_lat']
    if (survey.groupby(keys).segment.nunique() > 1).any():
        raise ValueError('A survey coordinate corresponds to multiple segments.')
    points = pd.DataFrame(dict(zip(keys, (coords.iloc[:, i].round(5) for i in range(2)))))
    fields = keys + ['survey_row', 'branch', 'along_rupture_km_raw', 'segment', 'source_chainage_anomaly']
    result = points.merge(survey[fields].drop_duplicates(keys), on=keys, how='left', sort=False, validate='many_to_one')
    if result.segment.isna().any():
        raise ValueError('Some WC rows could not be matched to the survey by longitude and latitude.')
    traces = read_wc_trace(trace_path)
    d = pd.DataFrame({
        branch: [line.distance(Point(p)) for p in project(coords.to_numpy(), 32648)]
        for branch, line in traces.items()
    })
    result['nearest_mapped_branch'] = d.idxmin(axis=1)
    result['distance_to_assigned_branch_m'] = [d.loc[i, b] for i, b in enumerate(result.branch)]
    result['nearest_trace_disagrees'] = result.branch != result.nearest_mapped_branch
    return result.drop(columns=keys), traces


def evaluate(X, y, xy, splits):
    observed = y.to_numpy()
    prediction, baseline, nearest = (np.full(len(X), np.nan) for _ in range(3))
    metrics = []
    for label, train, test in splits:
        if len(train) == 0 or len(test) < 2 or np.isfinite(prediction[test]).any():
            raise ValueError(f'Invalid split: {label}')
        model = make_model(X)
        model.fit(X.iloc[train], y.iloc[train])
        prediction[test] = model.predict(X.iloc[test])
        baseline[test] = observed[train].mean()
        nearest[test] = cKDTree(xy[train]).query(xy[test])[0] / 1000.
        metrics.append(dict(
            group=label, n_train=len(train), **scores(observed[test], prediction[test]),
            mean_observed_m=float(observed[test].mean()), mean_predicted_m=float(prediction[test].mean()),
            min_train_distance_km=float(nearest[test].min()),
            median_train_distance_km=float(np.median(nearest[test])),
            design_rank=int(model.named_steps['ols'].rank_),
            design_columns=int(model.named_steps['ols'].n_features_in_),
        ))
    if not np.isfinite(prediction).all():
        raise ValueError('Missing or invalid out-of-fold predictions.')
    return prediction, baseline, nearest, metrics


def segment_splits(segment, names):
    for name in names:
        test = segment == name
        if test.any():
            yield name, np.flatnonzero(~test), np.flatnonzero(test)


def grid_groups(X, y, xy):
    cell = np.floor(xy / 5000.).astype(int)
    group = pd.factorize(pd.MultiIndex.from_arrays(cell.T))[0]
    splits = [(str(i), tr, te) for i, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, group), 1)]
    return group, splits


def plot_results(path, event, xy, epsg, traces, segments, names, y, pred, grid_pred):
    fig, (ax, fit) = plt.subplots(1, 2, figsize=(13.6, 6.0), layout='constrained')
    origin = np.floor(xy.min(axis=0) / 1000) * 1000
    km = (xy - origin) / 1000
    for trace in traces.values():
        for part in trace.geoms:
            line = (np.asarray(part.coords) - origin) / 1000
            ax.plot(line[:, 0], line[:, 1], color='.66', linewidth=.8, zorder=1)
    for color, name in zip(plt.get_cmap('tab10').colors, names):
        mask = segments == name
        ax.scatter(*km[mask].T, color=color, label=f'{name} (n={mask.sum()})', s=21, zorder=3)
        fit.scatter(y[mask], pred[mask], color=color, s=22, alpha=.75)
    if event == 'CC':
        anchors = (project(np.array(CC_ANCHORS), epsg) - origin) / 1000
        ax.scatter(*anchors.T, marker='x', color='black', s=46, linewidth=1.3, label='Approx. boundary', zorder=4)
    margin = np.maximum(np.ptp(km, axis=0) * .12, 2.)
    ax.set(xlabel=f'UTM easting minus {origin[0]:.0f} m (km)',
           ylabel=f'UTM northing minus {origin[1]:.0f} m (km)',
           xlim=(km[:,0].min()-margin[0], km[:,0].max()+margin[0]),
           ylim=(km[:,1].min()-margin[1], km[:,1].max()+margin[1]),
           title=f'{event} | Test groups by rupture segment', aspect='equal')
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=3, fontsize=8)
    ax.grid(alpha=.13)
    vmin = min(0., float(pred.min()))
    vmax = max(float(y.max()), float(pred.max()))
    fit.plot([vmin, vmax], [vmin, vmax], linestyle='--', color='.42', linewidth=1)
    m, g = scores(y, pred), scores(y, grid_pred)
    fit.set(xlabel='Observed vertical offset (m)', ylabel='Out-of-fold prediction (m)',
            title=f'Leave-one-segment-out | R²={m["r2"]:.3f}, RMSE={m["rmse_m"]:.3f} m\n'
                  f'5-km grid reference | R²={g["r2"]:.3f}, RMSE={g["rmse_m"]:.3f} m')
    fit.grid(alpha=.15)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run_segment(event, args):
    path, epsg, names = (args.cc, 32651, CC_NAMES) if event == 'CC' else (args.wc, 32648, WC_NAMES)
    X, y, coords, _, audit = read_data(path, None, 'cyclic')
    lonlat = coords.to_numpy()
    if event == 'CC':
        lonlat = cc_to_wgs84(lonlat, args.cc_coordinates)
        assignment, traces = cc_assign(lonlat, args.cc_trace)
        audit['coordinate_crs_assumption'] = args.cc_coordinates + ' geographic'
        audit['spatial_processing_crs'] = 'EPSG:32651 after datum conversion if needed'
    else:
        assignment, traces = wc_assign(coords, args.wc_survey, args.wc_trace)
    segments = assignment.segment.to_numpy()
    check = pd.concat([coords, assignment[['segment']]], axis=1)
    if (check.groupby(list(coords)).segment.nunique() > 1).any():
        raise ValueError('Same-coordinate rows split across segments.')
    xy = project(lonlat, epsg)
    group, grid_splits = grid_groups(X, y, xy)
    grid_pred, grid_base, grid_dist, grid_details = evaluate(X, y, xy, grid_splits)
    pred, base, seg_dist, segment_details = evaluate(X, y, xy, segment_splits(segments, names))

    out = args.output / event
    out.mkdir(exist_ok=True)
    table = pd.concat([coords, assignment], axis=1)
    table.insert(0, 'excel_row', np.arange(2, len(X) + 2))
    table['observed_vertical_m'] = y
    table['segment_oof_prediction_m'] = pred
    table['segment_oof_residual_m'] = pred - y
    table['segment_baseline_m'] = base
    table['segment_nearest_training_km'] = seg_dist
    table['grid_block'] = group
    table['grid_fold'] = 0
    for fold, _, test in grid_splits:
        table.loc[test, 'grid_fold'] = int(fold)
    table['grid_oof_prediction_m'] = grid_pred
    table['grid_baseline_m'] = grid_base
    table['grid_nearest_training_km'] = grid_dist
    comparisons = [
        ('leave_one_segment_out', pred, base, seg_dist, len(segment_details)),
        ('grid_5km_5fold', grid_pred, grid_base, grid_dist, 5),
    ]
    if event == 'CC' and args.cc_coordinates == 'TWD67':
        _, old_splits = grid_groups(X, y, project(coords.to_numpy(), epsg))
        old_pred, old_base, old_dist, _ = evaluate(X, y, xy, old_splits)
        table['legacy_grid_fold'] = 0
        for fold, _, test in old_splits:
            table.loc[test, 'legacy_grid_fold'] = int(fold)
        table['legacy_grid_oof_prediction_m'] = old_pred
        comparisons.append(('grid_5km_legacy_coordinates', old_pred, old_base, old_dist, 5))
    write_csv(table, out / 'predictions_and_assignments.csv')
    write_csv(pd.DataFrame(segment_details), out / 'segment_metrics.csv')
    write_csv(pd.DataFrame(grid_details), out / 'grid_metrics.csv')
    write_json(out / 'data_audit.json', audit)
    plot_results(out / 'segments_and_predictions.png', event, xy, epsg, traces, segments, names, y, pred, grid_pred)
    if hashlib.sha256(path.read_bytes()).hexdigest() != audit['sha256']:
        raise ValueError(f'{event} input changed during evaluation.')

    results = []
    for method, predictions, baseline, nearest, folds in comparisons:
        for name, estimate in [('OLS', predictions), ('Training-mean baseline', baseline)]:
            results.append(dict(event=event, evaluation=method, model=name, folds=folds,
                                **scores(y, estimate), median_nearest_training_km=float(np.median(nearest)),
                                share_nearest_training_under_1km=float(np.mean(nearest < 1.))))
    if event == 'CC':
        sensitivity = []
        for delta in [-.005, 0., .005]:
            alt = np.array(names)[np.digitize(assignment.trace_lat, np.array(CC_ANCHORS)[:,1] + delta)]
            alt_pred, *_ = evaluate(X, y, xy, segment_splits(alt, names))
            sensitivity.append(dict(boundary_latitude_shift_deg=delta, reassigned=int((alt != segments).sum()),
                                    **scores(y, alt_pred)))
        write_csv(pd.DataFrame(sensitivity), out / 'approximate_boundary_sensitivity.csv')
    return results

def run_grid_regressions(event, args):
    path = args.cc if event == 'CC' else args.wc
    X, y, coords, same_coordinate, audit = read_data(path, None, 'raw')
    out = args.reference / event
    out.mkdir(parents=True, exist_ok=True)
    tuning = out / 'tuning'
    tuning.mkdir(exist_ok=True)
    lonlat, xy, cells, groups, epsg = coordinates_and_grid(coords, event, args.cc_coordinates, args.block_km)
    splits = list(GroupKFold(n_splits=args.folds).split(X, y, groups))
    oof, ols, base = [np.full(len(y), np.nan) for _ in range(3)]
    folds = np.zeros(len(y), dtype=int)
    for i, (_, te) in enumerate(splits, 1): folds[te] = i
    audit.update({'input_coordinate_datum': args.cc_coordinates if event == 'CC' else 'WGS84',
                  'projected_epsg': epsg, 'nonempty_grid_cells': int(len(np.unique(groups))),
                  'buffer_km': 0})
    write_json(out / 'data_audit.json', audit)
    encoded, _ = prepare_features(X, 'cyclic')
    details, metrics, rows = [], [], []
    print(f'{event}: {len(y)} rows, {X.shape[1]} candidate features, {len(np.unique(groups))} grid cells', flush=True)
    for k, (tr, te) in enumerate(splits, 1):
        assert not set(groups[tr]) & set(groups[te])
        assert not set(same_coordinate[tr]) & set(same_coordinate[te])
        bundle, det = tune_gam(X.iloc[tr], y.iloc[tr], groups[tr], args, tuning, f'outer_fold_{k}')
        oof[te] = predict(bundle, X.iloc[te])
        ols[te] = make_model(encoded).fit(encoded.iloc[tr], y.iloc[tr]).predict(encoded.iloc[te])
        base[te] = y.iloc[tr].mean()
        details.append({'fold': k, 'n_train': len(tr), 'n_test': len(te), **det})
        for name, pred in [('GAM', oof[te]), ('OLS', ols[te]), ('Training-mean baseline', base[te])]:
            rows.append({'event': event, 'model': name, 'fold': k, **scores(y.iloc[te], pred)})
        rows.append({'event': event, 'model': 'GAM training', 'fold': k, **scores(y.iloc[tr], predict(bundle, X.iloc[tr]))})
        write_csv(pd.DataFrame(rows), out / 'fold_metrics.csv')
        print(f'{event} fold {k}: test R2={scores(y.iloc[te],oof[te])["r2"]:.3f}', flush=True)
    for name, prediction in [('GAM', oof), ('OLS', ols), ('Training-mean baseline', base)]:
        metrics.append({'event': event, 'evaluation': 'grid_5km_oof', 'model': name, **scores(y, prediction)})
    table = pd.DataFrame({'excel_row': np.arange(len(X))+2, 'POINT_X': coords.iloc[:,0], 'POINT_Y': coords.iloc[:,1],
                          'longitude_wgs84': lonlat[:,0], 'latitude_wgs84': lonlat[:,1],
                          'grid_easting_index': cells[:,0], 'grid_northing_index': cells[:,1], 'grid_block': groups,
                          'grid_fold': folds, 'observed_vertical_m': y, 'gam_oof_prediction_m': oof,
                          'ols_oof_prediction_m': ols, 'training_mean_prediction_m': base, 'gam_oof_residual_m': oof-y})
    write_csv(table, out / 'oof_predictions.csv')
    write_json(out / 'selected_parameters.json', details)
    write_csv(pd.DataFrame(metrics), out / 'metrics_summary.csv')
    return metrics

def run_grid_tree(model, event, args):
    source = args.cc if event == 'CC' else args.wc
    X, y, coords, coord_groups, audit = read_data(source, None, 'cyclic')
    ref = args.reference/event
    ref_audit = json.loads((ref/'data_audit.json').read_text(encoding='utf-8'))
    if audit['sha256'] != ref_audit['sha256']:
        raise ValueError(f'{event}: input differs from GAM data. Rerun GAM on the new input before comparing.')
    reference = pd.read_csv(ref/'oof_predictions.csv')
    np.testing.assert_allclose(y, reference.observed_vertical_m, atol=0, rtol=0)
    np.testing.assert_allclose(coords.to_numpy(), reference[['POINT_X','POINT_Y']], atol=1e-10)
    groups, fold_ids = reference.grid_block.to_numpy(), reference.grid_fold.to_numpy()
    lonlat, xy, cells, computed_groups, _ = coordinates_and_grid(coords, event, args.cc_coordinates, 5.)
    np.testing.assert_array_equal(groups, computed_groups)
    out = args.output/model/event
    out.mkdir(parents=True, exist_ok=True)
    tuning = out/'tuning'
    tuning.mkdir(exist_ok=True)
    audit.update({'grid_reference': str(ref/'oof_predictions.csv'), 'grid_size_km': 5,
                  'grid_cells': int(len(np.unique(groups))), 'cc_datum': args.cc_coordinates,
                  'same_outer_and_inner_splits_as_GAM': True})
    write_json(out/'data_audit.json', audit)
    oof = np.full(len(y), np.nan)
    fold_metrics, selected, metrics = [], [], []
    print(f'{model} {event}: {len(y)} rows; {len(np.unique(groups))} nonempty grid cells', flush=True)
    for fold in sorted(np.unique(fold_ids)):
        tr, te = np.flatnonzero(fold_ids!=fold), np.flatnonzero(fold_ids==fold)
        assert not set(groups[tr]) & set(groups[te])
        assert not set(coord_groups[tr]) & set(coord_groups[te])
        pipeline, details = tune_tree(model, X.iloc[tr], y.iloc[tr], groups[tr], args, tuning, f'outer_fold_{fold}')
        existing = pd.read_csv(ref/'tuning'/f'outer_fold_{fold}_inner_assignments.csv')
        current = pd.read_csv(tuning/f'outer_fold_{fold}_inner_assignments.csv')
        pd.testing.assert_frame_equal(existing[['excel_row','grid_block','inner_fold']], current[['excel_row','grid_block','inner_fold']])
        oof[te] = pipeline.predict(X.iloc[te])
        if not np.isfinite(oof[te]).all(): raise ValueError('Nonfinite predictions')
        selected.append({'event': event, 'model': model, 'fold': int(fold), **details})
        fold_metrics.append({'event': event, 'model': model, 'fold': int(fold), 'set': 'test', **scores(y.iloc[te], oof[te])})
        fold_metrics.append({'event': event, 'model': model, 'fold': int(fold), 'set': 'train', **scores(y.iloc[tr], pipeline.predict(X.iloc[tr]))})
        write_csv(pd.DataFrame(fold_metrics), out/'fold_metrics.csv')
        print(f'{model} {event} fold {fold}: test R2={scores(y.iloc[te], oof[te])["r2"]:.3f}, RMSE={scores(y.iloc[te],oof[te])["rmse_m"]:.3f}', flush=True)
    metrics.append({'event': event, 'evaluation': 'grid_5km_oof', 'model': model, **scores(y, oof)})
    table = reference[['excel_row','POINT_X','POINT_Y','longitude_wgs84','latitude_wgs84','grid_block','grid_fold','observed_vertical_m']].copy()
    table['prediction_m'], table['residual_m'] = oof, oof-y.to_numpy()
    write_csv(table, out/'oof_predictions.csv')
    write_json(out/'selected_parameters.json', selected)
    write_csv(pd.DataFrame(metrics),out/'metrics_summary.csv')
    return metrics

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('scheme', choices=('grid', 'segment'))
    parser.add_argument('--cc', type=Path, required=True, help='Chi-Chi feature workbook')
    parser.add_argument('--wc', type=Path, required=True, help='Wenchuan feature workbook')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cc-coordinates', choices=('TWD67', 'WGS84'), default='TWD67')
    parser.add_argument('--cc-trace', type=Path, help='CC segment mode: named rupture polylines in KML')
    parser.add_argument('--wc-survey', type=Path, help='WC segment mode: original survey transcription (.xlsx)')
    parser.add_argument('--wc-trace', type=Path, help='WC segment mode: WGS84 PolyLine .shp with matching .dbf')
    parser.add_argument('--jobs', type=int, default=2, help='Parallel inner grid fits for the tree ensembles')
    parser.set_defaults(block_km=5., folds=5, inner_folds=4, seed=42,
                        n_splines=[4, 6, 8], lambdas=[.01, .1, 1., 10., 100., 1000., 10000.])
    args = parser.parse_args()
    if args.scheme == 'segment' and not all([args.cc_trace, args.wc_survey, args.wc_trace]):
        parser.error('segment requires --cc-trace, --wc-survey and --wc-trace')
    args.output = args.output / args.scheme
    args.output.mkdir(parents=True, exist_ok=True)
    args.reference = args.output / 'GAM_OLS'
    rows = []
    with threadpool_limits(limits=1):
        for event in ('CC', 'WC'):
            if args.scheme == 'segment':
                rows.extend(run_segment(event, args))
            else:
                rows.extend(run_grid_regressions(event, args))
                for model in ('RF', 'XGBoost'):
                    rows.extend(run_grid_tree(model, event, args))
    summary = pd.DataFrame(rows)
    write_csv(summary, args.output / 'metrics_summary.csv')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
