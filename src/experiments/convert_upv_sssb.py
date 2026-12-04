"""Convert the UPV SSSB dataset (thermal logger + power supply/load logs) to npz.

Thermal: t_T (unix s), T (n, channels), ch (channel ids). Electrical: t_E, I, V, Iel, Ips.
Needs openpyxl and mat-io (in requirements.txt). Normally called by
src/experiments/download_data.py; by hand:

    python src/experiments/convert_upv_sssb.py <unzipped SSSB_Dataset dir> data/raw/upv_sssb [test names]
"""
import csv
import datetime as dt
import os
import re
import sys

import numpy as np
import openpyxl


def num(s):
    if s is None:
        return np.nan
    if isinstance(s, (int, float)):
        return float(s)
    s = str(s).strip().rstrip('VAW').replace(',', '.')
    try:
        return float(s)
    except ValueError:
        return np.nan


def ts(x):
    return x.timestamp() if isinstance(x, dt.datetime) else np.nan


def thermal_xlsx(path):
    ws = openpyxl.load_workbook(path, read_only=True).worksheets[0]
    hdr, rows = None, []
    for r in ws.iter_rows(values_only=True):
        if hdr is None:
            if r[0] == 'Scan Sweep Time (Sec)':
                hdr = r
            continue
        if r[0] is None:
            break
        rows.append(r)
    chans = [int(h.split(' ')[0]) for h in hdr[3::2] if h]
    t = np.array([ts(r[0]) for r in rows])
    T = np.array([[num(r[3 + 2 * k]) for k in range(len(chans))] for r in rows])
    return t, T, np.array(chans)


def thermal_csv(path):
    t, T, chans = [], [], None
    with open(path, encoding='utf-8-sig') as f:
        lines = f.read().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith('Scan Sweep Time'))
    hdr = lines[i].split(',')
    chans = [int(h.split(' ')[0]) for h in hdr[3::2] if h.strip()]
    for l in lines[i + 1:]:
        p = l.split(',')
        if len(p) < 3 or not p[0]:
            continue
        t.append(dt.datetime.strptime(p[0], '%Y-%m-%d %H:%M:%S.%f').timestamp())
        vals, k = [], 2
        # each channel: timestamp, int part, [frac part]; the decimal comma splits the value
        while k < len(p) and len(vals) < len(chans):
            ip = p[k + 1]
            fp = p[k + 2] if k + 2 < len(p) else ''
            if fp and not re.match(r'\d{4}-', fp):
                vals.append(float(ip + '.' + fp)); k += 3
            else:
                vals.append(float(ip)); k += 2
        T.append(vals)
    return np.array(t), np.array(T), np.array(chans)


def electrical(path, date):
    """Semicolon CSV or cleaned CSV/xlsx; returns t_unix, I, V, mode (PS = supply on, EL = load)."""
    rows = []
    if path.endswith('.xlsx'):
        ws = openpyxl.load_workbook(path, read_only=True).worksheets[0]
        it = ws.iter_rows(values_only=True)
        hdr = [str(h) for h in next(it)]
        rows = [dict(zip(hdr, r)) for r in it]
    else:
        with open(path, encoding='utf-8-sig', errors='replace') as f:
            first = f.readline()
            f.seek(0)
            delim = ';' if first.count(';') > first.count(',') else ','
            rows = list(csv.DictReader(f, delimiter=delim))
    def key(r, *names):
        for n in names:
            if n in r:
                return r[n]
        raise KeyError(names, list(r)[:20])
    t, I, V, Iel, Ips = [], [], [], [], []
    for r in rows:
        s = key(r, 'Time')
        if s is None or s == '' or s == 'Time':
            continue
        s = str(s).replace(',', '.')
        if re.match(r'\d{2}\.\d{2}\.\d{4}', s):
            d = dt.datetime.strptime(s, '%d.%m.%Y %H:%M:%S.%f')
        else:
            d = dt.datetime.combine(date, dt.datetime.strptime(s, '%H:%M:%S.%f').time())
        t.append(d.timestamp())
        I.append(num(key(r, 'I actual', 'IActual')))
        V.append(num(key(r, 'U actual', 'UActual')))
        Iel.append(num(key(r, 'I set (EL)', 'ISet_EL_')))
        Ips.append(num(key(r, 'I set (PS)', 'ISet_PS_')))
    t = np.array(t)
    # crossing midnight
    t = t + 86400 * np.concatenate([[0], np.cumsum(np.diff(t) < -40000)])
    return t, np.array(I), np.array(V), np.array(Iel), np.array(Ips)


W = 'Experimental Data_WithCooling Plate/'
N = 'Experimental Data_WithoutCooling Plate/'
TESTS = {
    # name: (thermal file, electrical file or None)
    'nocool_0.33C': (N + 'Thermal/0.33C_Temp.mat', N + 'Electrical/0.33C_Cleaned_con_segundos.csv'),
    'nocool_1C': (N + 'Thermal/ExtendedModule1C 0.csv', N + 'Electrical/1C_Cleaned.xlsx'),
    'nocool_EV': (N + 'Thermal/Temperature_Data_EV 0.xlsx', N + 'Electrical/EV_Profile.csv'),
    'nocool_Bus': (N + 'Thermal/Thermal_Bus_profile 0.xlsx', N + 'Electrical/Bus_Profile.csv'),
    'cool0.5_0.33C': (W + '1-0.33C/0.33C_0.4l_min_Temp 0.xlsx', W + '1-0.33C/0.33C_0.5l_min_Electrical.csv'),
    'cool0.5_1C': (W + '2-1C/1C_0.5l_min_Temp 0 0 0 0.xlsx', None),
    'cool1_1C': (W + '2-1C/1C_1l_min_Temp 0 0.xlsx', W + '2-1C/1C_1l_min_Electrical.csv'),
    'cool2_1C': (W + '2-1C/1C_2l_min_Temp 0 0 0.xlsx', W + '2-1C/1C_2l_min_Electrical.csv'),
    'cool0.5_Bus': (W + '3-DrivigCycles/0_5l_min_Bus_Temp 0 0.xlsx', W + '3-DrivigCycles/Bus_Electrical_0_5lmin.csv'),
    'cool1_Bus': (W + '3-DrivigCycles/1l_min_Bus_Temp 0.xlsx', W + '3-DrivigCycles/Bus_Electrical_1lmin.csv'),
    'cool0.5_EV': (W + '3-DrivigCycles/0_5l_min_EV_Temp 0 0 0.xlsx', W + '3-DrivigCycles/EV_Electrical_0_5lmin.csv'),
    'cool1_EV': (W + '3-DrivigCycles/1l_mim_EV_Temp 2 0.xlsx', W + '3-DrivigCycles/EV_Electrical_1lmin.csv'),
}


def convert(src, dst, only=None):
    """Write one npz per test in TESTS (or only those named) from the unzipped dataset dir src."""
    os.makedirs(dst, exist_ok=True)
    for name in only or list(TESTS):
        tf, ef = TESTS[name]
        p = os.path.join(src, tf)
        if p.endswith('.xlsx'):
            t, T, ch = thermal_xlsx(p)
        elif p.endswith('.csv'):
            t, T, ch = thermal_csv(p)
        else:
            from matio import load_from_mat
            m = load_from_mat(p)
            df = m['CleanTable']
            t = np.array([x.timestamp() for x in df['ScanTime']]) if not np.issubdtype(df['ScanTime'].dtype, np.datetime64) else df['ScanTime'].astype('int64').to_numpy() / 1e9 - dt.datetime(2025, 4, 11).astimezone().utcoffset().total_seconds()
            ch = np.array([int(c[4:]) for c in df.columns if c.startswith('Temp')])
            T = df[[c for c in df.columns if c.startswith('Temp')]].to_numpy(dtype=float)
            print('mat dtype', df['ScanTime'].dtype, df['ScanTime'].iloc[0], dt.datetime.fromtimestamp(t[0]))
        out = dict(t_T=t, T=T, ch=ch)
        if ef:
            date = dt.datetime.fromtimestamp(t[0]).date()
            te, I, V, Iel, Ips = electrical(os.path.join(src, ef), date)
            out.update(t_E=te, I=I, V=V, Iel=Iel, Ips=Ips)
        np.savez(os.path.join(dst, name + '.npz'), **out)
        print(name, T.shape, ch, dt.datetime.fromtimestamp(t[0]), dt.datetime.fromtimestamp(t[-1]),
              (dt.datetime.fromtimestamp(out['t_E'][0]), dt.datetime.fromtimestamp(out['t_E'][-1]), len(out['t_E'])) if ef else '')


if __name__ == '__main__':
    convert(sys.argv[1], sys.argv[2], sys.argv[3:] or None)
