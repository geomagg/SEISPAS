"""
Terremotos num canal continuo (toolbar "Terremotos", Computation >
Terremotos no dado...).

Catalog: USGS FDSN event service (public, no login). Only the dates of the
data and the minimum magnitude are sent -- never the position of the
receiver nor any data. The answer is kept as .csv in NOISE/SISMOS (used
again without internet).

For each event: distance / azimuth receiver - epicentre, first P (P, Pdif
or PKP) and S times traced in IASP91 (Kennett & Engdahl 1991), surface
wave window U = 4.2 to 2.6 km/s. The catalog says WHEN to look; the data
say whether the event is there:
  - P: 0.5-2 Hz, largest 2 s mean energy from 5 s before to 30 s after the
    predicted P;
  - surface waves: 0.04-0.1 Hz (T = 10-25 s), largest energy sustained
    over 80 s (the smallest of 4 means of 20 s: a spike does not count)
    in the surface wave window;
  each against the largest value of the SAME statistic in the
  noise before the P (40 min or more), MARGIN_DB above it. Only the P
  confirms ('visto'); surface waves alone = 'possivel', because their
  window is long (up to 40 min) and other events fall in it. Checked at
  random times of the PRM node 40200161 (Feb 2026): P 0 false in 261;
  surface waves alone ~1 in 4. At 2 km of water the sea
  surface waves do not reach the seafloor in 0.04-0.1 Hz (1/cosh(kH)),
  which makes the surface wave band very quiet.
  Steps of the DC level at record borders fake low-frequency energy: a
  window with steps is flagged 'degraus' and its surface wave not counted.
Limits: one receiver; another event (or a local noise) in the same window
also counts; a hydrophone sees S only through its conversion to P at the
seafloor; travel times without ellipticity / local structure (~1-2 s).
"""
import csv
import datetime
import io
import math
import os
import threading
import urllib.parse
import urllib.request

import numpy as np
from scipy.signal import butter, sosfiltfilt, spectrogram
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
                             QComboBox, QDoubleSpinBox, QCheckBox,
                             QPushButton, QMessageBox, QApplication,
                             QFileDialog, QTableWidget, QTableWidgetItem,
                             QAbstractItemView, QSplitter, QWidget)

import spectro

TITLE = 'Terremotos no dado'
USGS_URL = 'https://earthquake.usgs.gov/fdsnws/event/1/query'
TIMEOUT = 40
DEFAULTS = dict(mmin=5.5, seen=False)
P_BAND, L_BAND = (0.5, 2.0), (0.04, 0.1)
U_FAST, U_SLOW = 4.2, 2.6            # group velocities of the surface waves, km/s
MARGIN_DB = 3.0
NOISE_S = 2400.0                     # noise before the P
KM_DEG = 111.195
FS_MAX = 20.0                        # the analysis is done at <= 20 Hz


# ---------------------------------------------------------------- IASP91
_R = 6371.0
# (bottom depth km, Vp, Vs polynomials in x = r / 6371)
_IASP = (
    (20., (5.8,), (3.36,)), (35., (6.5,), (3.75,)),
    (120., (8.78541, -.74953), (6.706231, -2.248585)),
    (210., (25.41389, -17.69722), (5.7502, -1.2742)),
    (410., (30.78765, -23.25415), (15.24213, -11.08552)),
    (660., (29.38896, -21.40656), (17.70732, -13.50652)),
    (760., (25.96984, -16.93412), (20.7689, -16.53147)),
    (2740., (25.1486, -41.1538, 51.9932, -26.6083),
     (12.9303, -21.2590, 27.8988, -14.1080)),
    (2889., (14.49470, -1.47089), (8.16616, -1.58206)),
    (5153.9, (10.03904, 3.75665, -13.67046), None),
    (6371., (11.24094, 0., -4.09689), None))


def _layers(wave, depth):
    """ Thin shells (r top, r bottom, v top, v bottom); the source depth is
    one of the edges. S: mantle only. """
    out, top = [], 0.0
    for bot, vp, vs in _IASP:
        pol = vp if wave == 'P' else vs
        if pol is None:
            break
        e = np.linspace(top, min(bot, _R - 1.0), max(2, int((bot - top) / 10.0) + 2))
        if top < depth < bot:
            e = np.unique(np.r_[e, depth])
        v = np.polyval(pol[::-1], (_R - e) / _R)
        out.append(np.stack([_R - e[:-1], _R - e[1:], v[:-1], v[1:]]))
        top = bot
    return np.concatenate(out, 1)


def _rays(wave, depth):
    """ (p s/rad, distance deg, time s) of the rays leaving the source
    downwards and, for a buried source, upwards; exact in each shell with
    v = a r^b. """
    r1, r2, v1, v2 = _layers(wave, depth)
    k = 1.0 / (1.0 - np.log(v1 / v2) / np.log(r1 / r2))
    u1, u2 = r1 / v1, r2 / v2
    above = r2 >= _R - depth - 1e-6
    us = (_R - depth) / (v2[above][-1] if above.any() else v1[0])
    p = np.linspace(us * 1e-4, us * 0.99999, 4000)
    D, T = np.zeros_like(p), np.zeros_like(p)
    Du, Tu = np.zeros_like(p), np.zeros_like(p)
    alive = np.ones(len(p), bool)
    for i in range(len(r1)):
        go = alive & (u1[i] > p)
        q1 = np.sqrt(np.maximum(u1[i] ** 2 - p ** 2, 0.0))
        q2 = np.sqrt(np.maximum(u2[i] ** 2 - p ** 2, 0.0))
        d = k[i] * (np.arccos(np.minimum(p / u1[i], 1)) - np.arccos(np.minimum(p / u2[i], 1)))
        t = k[i] * (q1 - q2)
        n = 1.0 if above[i] else 2.0
        D += np.where(go, n * d, 0.0)
        T += np.where(go, n * t, 0.0)
        if above[i]:
            Du += d
            Tu += t
        alive = go & (u2[i] > p)
    if wave == 'S':                      # would enter the core: no S
        D[alive] = np.nan
    return p, np.degrees(D), T, np.degrees(Du), Tu


def _first(D, T, delta):
    """Earliest time at distance `delta` among the branches of D(p)."""
    a, b = D[:-1], D[1:]
    with np.errstate(invalid='ignore'):
        hit = np.flatnonzero(((a - delta) * (b - delta) <= 0) & (np.abs(b - a) < 3.0))
    if not len(hit):
        return None
    w = (delta - a[hit]) / np.where(b[hit] == a[hit], 1e-12, b[hit] - a[hit])
    return float(np.min(T[:-1][hit] + w * (T[1:][hit] - T[:-1][hit])))


def travelTimes(delta, depth):
    """ (P time s, P phase name, S time s or None) at `delta` degrees for a
    source at `depth` km: P up to the core shadow, then Pdif (slides along
    the core) and PKP from 114 deg. """
    depth = float(min(max(depth, 0.0), 700.0))
    out = []
    for wave in 'PS':
        p, D, T, Du, Tu = _rays(wave, depth)
        ucmb = (_R - 2889.0) / np.polyval(
            (_IASP[8][1] if wave == 'P' else _IASP[8][2])[::-1], (_R - 2889.0) / _R)
        man = p > ucmb
        tt = [x for x in (_first(D[man], T[man], delta),
                          _first(Du, Tu, delta) if depth > 0 else None) if x is not None]
        name = wave
        if not tt:
            i = int(np.flatnonzero(man)[0])          # ray grazing the core
            if wave == 'P' and delta > 114.0:
                t = _first(D[~man], T[~man], delta)
                tt, name = [t] if t is not None else [], 'PKP'
            elif delta > D[i] and delta <= 114.0:
                tt = [T[i] + p[i] * math.radians(delta - D[i])]
                name = wave + 'dif'
        out.append((min(tt) if tt else None, name))
    return out[0][0], out[0][1], out[1][0]


def distAz(lat0, lon0, lat, lon):
    """Great-circle distance and azimuth (deg) from (lat0, lon0)."""
    a0, a, dl = math.radians(lat0), math.radians(lat), math.radians(lon - lon0)
    y = math.sin(dl) * math.cos(a)
    x = math.cos(a0) * math.sin(a) - math.sin(a0) * math.cos(a) * math.cos(dl)
    z = math.sin(a0) * math.sin(a) + math.cos(a0) * math.cos(a) * math.cos(dl)
    return math.degrees(math.atan2(math.hypot(x, y), z)), math.degrees(math.atan2(y, x)) % 360


# ---------------------------------------------------------------- catalog
def catalogQuery(t0, t1, mmin):
    """(url, cache file name) for the whole days around t0..t1 (s, UTC)."""
    day = datetime.timedelta(days=1)
    a = (spectro._utc(t0 - 7200.0)).date()
    b = spectro._utc(t1).date() + day
    q = dict(format='csv', starttime=a.isoformat(), endtime=b.isoformat(),
             minmagnitude='%.1f' % mmin, eventtype='earthquake', orderby='time-asc')
    return (USGS_URL + '?' + urllib.parse.urlencode(q),
            'usgs_%s_%s_M%.1f.csv' % (a.strftime('%Y%m%d'), b.strftime('%Y%m%d'), mmin))


def download(url):
    with urllib.request.urlopen(url, timeout=TIMEOUT) as r:
        return r.read().decode('utf-8', 'replace')


def parseCatalog(text):
    """ Events of a USGS .csv: list of dicts t (s since 1970, UTC), lat,
    lon, depth, mag, magtype, place, id. """
    out = []
    rd = csv.DictReader(io.StringIO(text))
    if not rd.fieldnames or not {'time', 'latitude', 'longitude', 'mag'} <= set(rd.fieldnames):
        raise ValueError("nao e um catalogo .csv do USGS")
    for r in rd:
        try:
            t = datetime.datetime.strptime(r['time'].rstrip('Z')[:23], '%Y-%m-%dT%H:%M:%S.%f')
            out.append(dict(t=(t - datetime.datetime(1970, 1, 1)).total_seconds(),
                            lat=float(r['latitude']), lon=float(r['longitude']),
                            depth=float(r.get('depth') or 10.0), mag=float(r['mag']),
                            magtype=r.get('magType') or '', place=r.get('place') or '',
                            id=r.get('id') or ''))
        except (ValueError, KeyError):
            continue
    return out


# ---------------------------------------------------------------- data
def segment(ch, a, b):
    """ Samples of the channel between times a and b on a uniform grid:
    (time, values, good, steps). good = False at the gaps and zeroed
    records (bridged by a straight line) and 20 s around; steps = times of
    the DC steps at the record borders. None without data. """
    lay = spectro.layout(ch)
    t, P, dt, X = lay['t'], lay['P'], lay['dt'], lay['X']
    k = np.flatnonzero((t > a - P) & (t < b) & lay['live'])
    if len(k) < 2:
        return None
    Y = np.asarray(X[k], float)
    nk = Y.shape[1]
    steps = np.zeros(0)
    if ch['kind'] == 'registros' and nk > 24:
        j = np.abs(np.median(Y[1:, 1:12], 1) - np.median(Y[:-1, -12:-1], 1))
        sd = np.minimum(Y[1:].std(1), Y[:-1].std(1))
        steps = t[k[1:]][(j > 6.0 * np.maximum(sd, 1e-30)) & (np.diff(k) == 1)
                         & lay['cont'][k[1:]]]
    e = 0 if lay['uniform'] or nk < 8 else 1       # resampling edge effects
    idx = np.arange(e, nk - e)
    tt = (t[k][:, None] + idx[None, :] * dt).ravel()
    y = Y[:, idx].ravel()
    q = max(1, int(math.ceil(1.0 / dt / FS_MAX)))
    g = np.arange(max(a, tt[0]), min(b, tt[-1]), dt)
    if len(g) < 64:
        return None
    v = np.interp(g, tt, y)
    i = np.clip(np.searchsorted(tt, g), 1, len(tt) - 1)
    hole = (tt[i] - tt[i - 1]) > (2 * e + 1.6) * dt
    if q > 1:                                      # anti-alias, then decimate
        v = sosfiltfilt(butter(8, 0.4 / dt / q, fs=1.0 / dt, output='sos'), v)[::q]
        g, hole = g[::q], hole[::q]
    if hole.any():
        n = int(20.0 / (dt * q))
        c = np.r_[0, np.cumsum(hole)]
        m = np.arange(len(g))
        hole = c[np.minimum(m + n + 1, len(g))] - c[np.maximum(m - n, 0)] > 0
    return g, v, ~hole, steps


def bandpass(v, fs, band):
    return sosfiltfilt(butter(3, [band[0], min(band[1], 0.45 * fs)], 'band',
                              fs=fs, output='sos'), v - v.mean())


def _margin(g, z, good, win, a, b, n0, n1, hold=1):
    """ dB of the largest `win` s mean energy in a..b above the largest one
    in the noise n0..n1 (hold > 1: energy kept over `hold` means in a
    row). None if the window or the noise is not covered. """
    fs = 1.0 / (g[1] - g[0])
    n = max(1, int(win * fs))
    e = np.convolve(z * z, np.ones(n) / n, 'same')
    if hold > 1:
        e = np.min([np.roll(e, int((i - (hold - 1) / 2.0) * n)) for i in range(hold)], 0)
    sel = (g >= a) & (g <= b)
    if sel.sum() < 0.9 * (b - a) * fs or good[sel].mean() < 0.9:
        return None
    noi = (g >= n0) & (g < n1) & good
    if noi.sum() < max(300.0, 4 * win) * fs:
        return None
    top = e[sel & good].max()
    return 10 * math.log10(max(top, 1e-300) / max(e[noi].max(), 1e-300))


def predict(ev, lat, lon):
    """Distance, azimuth and expected arrivals, added to the event."""
    d, az = distAz(lat, lon, ev['lat'], ev['lon'])
    p, name, s = travelTimes(d, ev['depth'])
    km = d * KM_DEG
    ev.update(delta=d, az=az, tp=p, pname=name, ts=s, tl0=km / U_FAST, tl1=km / U_SLOW)
    return ev


def analyse(ch, ev):
    """ Is the event in the data? Adds to ev: p_db, l_db (margin over the
    largest noise, None = no data), steps, state (text) and rank (2 = seen,
    1 = possible, 0). """
    ev.update(p_db=None, l_db=None, steps=0, state='sem dado', rank=0)
    tp = ev['tp'] if ev['tp'] is not None else ev['tl0']
    b = ev['t'] + max(ev['tl1'], tp + 60.0) + 120.0
    a, c = max(ev['tl0'], tp + 60.0), max(ev['tl1'], tp + 180.0)
    nl = max(NOISE_S, 1.5 * (c - a))           # noise longer than the window
    s = segment(ch, ev['t'] + tp - nl - 60.0, b)
    if s is None:
        return ev
    g, v, good, steps = s
    fs = 1.0 / (g[1] - g[0])
    g = g - ev['t']
    st = steps - ev['t']
    n0, n1 = tp - NOISE_S, tp - 15.0
    if ev['tp'] is not None and fs > 2.5 * P_BAND[0]:
        ev['p_db'] = _margin(g, bandpass(v, fs, P_BAND), good, 2.0,
                             tp - 5.0, tp + 30.0, n0, n1)
        if ((st > tp - 8) & (st < tp + 33)).any():
            ev['p_db'] = None
    ev['l_db'] = _margin(g, bandpass(v, fs, L_BAND), good, 20.0, a, c,
                         tp - nl, n1 - 60.0, hold=4)
    ev['steps'] = int(((st > tp - nl) & (st < c + 60)).sum())
    if ev['steps']:
        ev['l_db'] = None
    p = ev['p_db'] is not None and ev['p_db'] >= MARGIN_DB
    l = ev['l_db'] is not None and ev['l_db'] >= MARGIN_DB
    if p:
        ev.update(state='visto: P + superficie' if l else 'visto: P', rank=2)
    elif l:
        ev.update(state='possivel: so superficie', rank=1)
    elif ev['steps']:                # they also raise the noise of the P
        ev['state'] = 'degraus no dado'
    elif ev['p_db'] is not None or ev['l_db'] is not None:
        ev['state'] = 'nao visto'
    return ev


# ---------------------------------------------------------------- drawing
INK, MUTED, BLUE, ORANGE = '#0b0b0b', '#52514e', '#2a78d6', '#eb6834'
_coast = None


def coastLines():
    """Country outlines of the world map QGIS installs: lon, lat (NaN between)."""
    global _coast
    if _coast is not None:
        return _coast
    lon, lat = [], []
    try:
        from osgeo import ogr
        from qgis.core import QgsApplication
        ds = ogr.Open(os.path.join(QgsApplication.pkgDataPath(), 'resources',
                                   'data', 'world_map.gpkg'))
        for f in ds.GetLayerByName('countries'):
            g = f.GetGeometryRef().Simplify(0.25)
            for i in range(g.GetGeometryCount() or 1):
                h = g.GetGeometryRef(i) if g.GetGeometryCount() else g
                if h.GetGeometryName() == 'POLYGON':
                    h = h.GetGeometryRef(0)
                if h is not None and h.GetPointCount() > 3:
                    a = np.array(h.GetPoints())
                    lon += [a[:, 0], [np.nan]]
                    lat += [a[:, 1], [np.nan]]
    except Exception:                               # noqa: BLE001 -- map only
        pass
    _coast = ((np.concatenate(lon), np.concatenate(lat)) if lon
              else (np.zeros(0), np.zeros(0)))
    return _coast


def _azimuthal(lat0, lon0, lat, lon):
    """Azimuthal equidistant x, y (deg) centred at the receiver."""
    a0, a, dl = np.radians(lat0), np.radians(lat), np.radians(np.asarray(lon) - lon0)
    y = np.sin(dl) * np.cos(a)
    x = np.cos(a0) * np.sin(a) - np.sin(a0) * np.cos(a) * np.cos(dl)
    d = np.degrees(np.arctan2(np.hypot(x, y),
                              np.sin(a0) * np.sin(a) + np.cos(a0) * np.cos(a) * np.cos(dl)))
    th = np.arctan2(y, x)
    return d * np.sin(th), d * np.cos(th)


def drawMap(ax, lat, lon, events, cur=None):
    """Epicentres around the receiver: distance and azimuth are true."""
    lo, la = coastLines()
    if len(lo):
        x, y = _azimuthal(lat, lon, la, lo)
        jump = np.hypot(np.diff(x), np.diff(y)) > 40       # across the antipode
        x = np.insert(x, np.flatnonzero(jump) + 1, np.nan)
        y = np.insert(y, np.flatnonzero(jump) + 1, np.nan)
        ax.plot(x, y, color='#b9b8b0', lw=0.5, zorder=1)
    th = np.linspace(0, 2 * np.pi, 181)
    for d in (30, 60, 90, 120, 150, 180):
        ax.plot(d * np.sin(th), d * np.cos(th), color='#d6d5cd', lw=0.6, zorder=0)
        ax.text(0, -d, '%d°' % d, fontsize=7, color=MUTED, ha='center', va='center')
    for rank, col, lab in ((0, '#a8a79f', 'nao visto / sem dado'),
                           (1, BLUE, 'possivel'), (2, ORANGE, 'visto')):
        ev = [e for e in events if e['rank'] == rank]
        if ev:
            x, y = _azimuthal(lat, lon, [e['lat'] for e in ev], [e['lon'] for e in ev])
            ax.scatter(x, y, s=[10 + 14 * max(e['mag'] - 4.5, 0) ** 2 for e in ev], c=col,
                       edgecolors='w', linewidths=0.6, zorder=3 + rank, label=lab)
    if cur is not None:
        x, y = _azimuthal(lat, lon, cur['lat'], cur['lon'])
        ax.plot([0, x], [0, y], color=INK, lw=1, zorder=2)
        ax.scatter([x], [y], s=170, facecolors='none', edgecolors=INK, zorder=7)
    ax.plot([0], [0], marker='^', color=INK, ms=8, zorder=8)
    ax.set_aspect('equal')
    ax.set_xlim(-184, 184)
    ax.set_ylim(-184, 184)
    ax.axis('off')
    if events:
        ax.legend(loc='lower left', fontsize=7, frameon=False, bbox_to_anchor=(-.05, -.3))


def drawEvent(fig, ch, ev, lat, lon, events):
    """ The event in the data: map, surface waves, P band, spectrogram and
    the P arrival from close up. """
    from matplotlib.colors import LinearSegmentedColormap
    fig.clear()
    gs = fig.add_gridspec(4, 2, width_ratios=[2.3, 1], height_ratios=[1, 1, 1.15, 1])
    a_l, a_p, a_s = (fig.add_subplot(gs[i, 0]) for i in range(3))
    a_z = fig.add_subplot(gs[3, :])
    a_m = fig.add_subplot(gs[:3, 1])
    drawMap(a_m, lat, lon, events, ev)
    a_m.set_title('Epicentros vistos do receptor', fontsize=9, loc='left')
    fig.suptitle('M%.1f  %s\n%s UTC, prof. %.0f km  |  %.1f° (%.0f km), azimute %.0f°\n'
                 'receptor %s, %s, %.0f m  |  %s'
                 % (ev['mag'], ev['place'],
                    spectro._utc(ev['t']).strftime('%Y-%m-%d (dia %j) %H:%M:%S'),
                    ev['depth'], ev['delta'], ev['delta'] * KM_DEG, ev['az'],
                    ch['id'], ch['sname'], ch['wdep'], ev['state']),
                 x=0.01, ha='left', fontsize=10, fontweight='bold')
    tp = ev['tp'] if ev['tp'] is not None else ev['tl0']
    t1 = max(ev['tl1'], tp + 180.0) + 420.0
    s = segment(ch, ev['t'] + min(tp - 420.0, 0.8 * tp), ev['t'] + t1)
    axs = (a_l, a_p, a_s, a_z)
    if s is None:
        for a in axs:
            a.axis('off')
        a_l.text(0.5, 0.5, 'Sem dado na hora deste sismo', ha='center',
                 transform=a_l.transAxes)
        return
    g, v, good, steps = s
    g = g - ev['t']
    fs = 1.0 / (g[1] - g[0])
    show = np.where(good, 1.0, np.nan)
    zl = bandpass(v, fs, L_BAND)
    zp = bandpass(v, fs, P_BAND) if fs > 2.5 * P_BAND[0] else None
    a_l.axvspan(ev['tl0'] / 60, ev['tl1'] / 60, color='#eef3fa', zorder=0)
    a_l.plot(g / 60, zl * show, lw=0.8, color=BLUE)
    a_l.set_title('0,04-0,1 Hz: ondas de superficie (faixa: U = %.1f a %.1f km/s)'
                  % (U_FAST, U_SLOW), loc='left', fontsize=9)
    a_p.set_title('0,5-2 Hz: onda P', loc='left', fontsize=9)
    a_z.set_title('Chegada da P de perto (0,5-2 Hz)', loc='left', fontsize=9)
    if zp is not None:
        a_p.plot(g / 60, zp * show, lw=0.5, color=ORANGE)
        if ev['tp'] is not None:
            w = (g > tp - 60) & (g < tp + 90)
            a_z.plot(g[w], (zp * show)[w], lw=0.9, color=ORANGE)
            a_z.axvline(tp, color=INK, ls='--', lw=1)
            a_z.set_xlim(tp - 60, tp + 90)
            a_z.text(tp + 1, 0.9, '%s prevista: %.0f s' % (ev['pname'], tp), fontsize=8,
                     transform=a_z.get_xaxis_transform())
    n = int(min(64.0 * fs, len(v) // 4))
    f, ts, Z = spectrogram(v, fs, window='hann', nperseg=n, noverlap=int(n * .85),
                           detrend='linear')
    Z = 10 * np.log10(Z + 1e-300)
    ts = ts + g[0]
    Z[:, ~good[np.clip(((ts - g[0]) * fs).astype(int), 0, len(good) - 1)]] = np.nan
    q = (f > 0.025) & (f < min(3.0, 0.45 * fs))
    if q.any() and np.isfinite(Z[q]).any():
        cm = LinearSegmentedColormap.from_list(
            'b', ['#f4f8fd', '#9ec5f4', '#3987e5', '#184f95', '#0d366b'])
        im = a_s.pcolormesh(ts / 60, f[q], Z[q], cmap=cm, shading='nearest', rasterized=True,
                            vmin=np.nanpercentile(Z[q], 5), vmax=np.nanpercentile(Z[q], 99.5))
        a_s.set_yscale('log')
        fig.colorbar(im, ax=a_s, pad=0.01).set_label('dB rel. 1 un²/Hz', fontsize=8)
    a_s.set_title('Espectrograma', loc='left', fontsize=9)
    a_s.set_ylabel('Hz')
    for a in (a_l, a_p, a_s):
        a.set_xlim(g[0] / 60, g[-1] / 60)
        for t, nm in ((ev['tp'], ev['pname']), (ev['ts'], 'S')):
            if t is not None:
                a.axvline(t / 60, color=INK, ls='--', lw=0.9)
                if a is not a_s:
                    a.text(t / 60, 0.9, ' ' + nm, fontsize=8,
                           transform=a.get_xaxis_transform())
        for t in steps - ev['t']:
            a.axvline(t / 60, color='#b3261e', lw=0.5, alpha=0.5)
    a_s.set_xlabel('minutos apos a origem')
    a_z.set_xlabel('segundos apos a origem')
    for a in (a_l, a_p, a_z):
        a.set_ylabel('un.')
        a.grid(axis='y', color='#e1e0d9', lw=0.6)
    for a in axs:
        a.tick_params(labelsize=8)
        a.spines[['top', 'right']].set_visible(False)


# ---------------------------------------------------------------- window
COLS = ('Origem (UTC)', 'M', 'No dado', 'Local', 'Dist.', 'Prof.', 'P', 'Sup.')
WIDTHS = (178, 42, 185, 230, 55, 70, 65, 65)


class QuakeWindow(QDialog):
    """ Non-modal window: events of the catalog in the time span of the
    channel (table, those seen in the data first marked) and the figure of
    the one clicked. lonlat(x, y) -> (lon, lat) of the receiver. """

    def __init__(self, parent, chans, out_dir, lonlat, params=None, on_params=None):
        super().__init__(parent)
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg,
                                                       NavigationToolbar2QT)
        self.setWindowTitle('%s -- %s' % (TITLE, os.path.basename(chans[0]['path'])))
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinMaxButtonsHint)
        self.chans, self.out_dir, self.lonlat = chans, out_dir, lonlat
        self.on_params = on_params
        self.events, self.cur, self.catalog, self.busy = [], None, [], False
        p = dict(DEFAULTS, **(params or {}))
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel('<b>Canal:</b>'))
        self.combo = QComboBox()
        for c in chans:
            self.combo.addItem('%s  %s  (%s)' % (c['id'], c['sname'], c['kind']))
        self.combo.setCurrentIndex(next((i for i, c in enumerate(chans)
                                         if c['sensor'] == 11), 0))
        self.combo.currentIndexChanged.connect(self._channelChanged)
        top.addWidget(self.combo, 1)
        top.addWidget(QLabel('Magnitude minima'))
        self.s_mag = QDoubleSpinBox()
        self.s_mag.setRange(2.5, 9.0)
        self.s_mag.setSingleStep(0.5)
        self.s_mag.setDecimals(1)
        self.s_mag.setValue(float(p['mmin']))
        self.s_mag.setToolTip('Longe (> 30 graus) so M >= ~5,5-6 aparece; perto, menos')
        top.addWidget(self.s_mag)
        self.b_usgs = QPushButton('Buscar no USGS')
        self.b_usgs.setStyleSheet(spectro.BTN_BLUE)
        self.b_usgs.setToolTip(
            'Baixa o catalogo publico do USGS para as datas do dado. So as datas e a '
            'magnitude minima sao enviadas; a posicao do receptor e o dado nao saem daqui')
        self.b_usgs.clicked.connect(self.search)
        top.addWidget(self.b_usgs)
        b = QPushButton('Abrir catalogo (.csv)...')
        b.setToolTip('Catalogo do USGS ja baixado (sem internet)')
        b.clicked.connect(self.openCatalog)
        top.addWidget(b)
        self.c_seen = QCheckBox('So vistos e possiveis')
        self.c_seen.setChecked(bool(p['seen']))
        self.c_seen.toggled.connect(lambda _: self.fillTable())
        top.addWidget(self.c_seen)
        self.b_png = QPushButton('Salvar PNG')
        self.b_png.setStyleSheet(spectro.BTN_GREEN)
        self.b_png.clicked.connect(self.savePng)
        top.addWidget(self.b_png)
        lay.addLayout(top)
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        split = QSplitter(Qt.Horizontal)
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setMinimumSectionSize(30)
        for i, n in enumerate(WIDTHS):
            self.table.setColumnWidth(i, n)
        self.table.itemSelectionChanged.connect(self._rowChosen)
        split.addWidget(self.table)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(figsize=(11, 9), constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.fig)
        rl.addWidget(NavigationToolbar2QT(self.canvas, self))
        rl.addWidget(self.canvas, 1)
        split.addWidget(right)
        split.setSizes([620, 980])
        lay.addWidget(split, 1)
        self.status = QLabel('<b>visto</b> = P na hora prevista, %.0f dB acima do maior '
                             'ruido anterior. <b>possivel</b> = so onda de superficie: pode '
                             'ser outro sismo ou ruido (acaso em ~1 de cada 4 janelas no dado '
                             'PRM de teste).' % MARGIN_DB)
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.resize(1650, 980)
        self.showInfo()

    def ch(self):
        return self.chans[self.combo.currentIndex()]

    def position(self):
        """(lat, lon) of the receiver, or None when the header has none."""
        c = self.ch()
        if not c['x'] and not c['y']:
            return None
        lon, lat = self.lonlat(c['x'], c['y'])
        return (lat, lon) if abs(lat) <= 90 and abs(lon) <= 360 else None

    def span(self):
        lay = spectro.layout(self.ch())
        return float(lay['t'][0]), float(lay['t'][-1] + lay['P'])

    def showInfo(self):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            txt = spectro.describe(self.ch())
            pos = self.position()
            txt += ('  |  lat %.3f, lon %.3f' % pos if pos else
                    '  |  <b>SEM COORDENADAS no cabecalho</b>')
        except (OSError, ValueError) as e:
            txt = 'Erro: %s' % e
        finally:
            QApplication.restoreOverrideCursor()
        self.info.setText(txt)

    def _channelChanged(self, _=None):
        self.showInfo()
        if self.catalog:
            self.run()

    def _ready(self):
        if self.busy:
            return False
        if not self.ch()['timed']:
            QMessageBox.warning(self, TITLE, 'O cabecalho nao tem a hora dos tracos: sem '
                                'ela nao da para comparar com o catalogo.')
            return False
        if self.position() is None:
            QMessageBox.warning(self, TITLE, 'O cabecalho nao tem as coordenadas do '
                                'receptor (rec_x, rec_y), ou o CRS do projeto nao serve.')
            return False
        return True

    def search(self):
        """Catalog from the USGS; the copy in out_dir when there is no net."""
        if not self._ready():
            return
        t0, t1 = self.span()
        url, name = catalogQuery(t0, t1, self.s_mag.value())
        path = os.path.join(self.out_dir, name)
        got = {}

        def work():
            try:
                got['text'] = download(url)
            except Exception as e:                   # noqa: BLE001 -- shown below
                got['err'] = str(e)
        th = threading.Thread(target=work, daemon=True)
        self._setBusy(True)
        self.info.setText('Baixando o catalogo do USGS...')
        th.start()
        while th.is_alive():
            QApplication.processEvents()
            th.join(0.05)
        self._setBusy(False)
        self.showInfo()
        text = got.get('text')
        try:
            if text is not None:
                cat = parseCatalog(text)
                os.makedirs(self.out_dir, exist_ok=True)
                with open(path, 'w', encoding='utf-8') as f:
                    f.write(text)
            elif os.path.isfile(path):
                with open(path, encoding='utf-8') as f:
                    cat = parseCatalog(f.read())
                QMessageBox.information(self, TITLE, 'Sem acesso ao USGS (%s).\nUsando a '
                                        'copia ja baixada:\n%s' % (got.get('err'), path))
            else:
                raise ValueError('Sem acesso ao USGS: %s' % got.get('err'))
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, TITLE, str(e))
            return
        self.catalog = cat
        if self.on_params:
            self.on_params(dict(mmin=self.s_mag.value(), seen=self.c_seen.isChecked()))
        self.run()

    def openCatalog(self):
        if not self._ready():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, 'Catalogo do USGS (.csv)', self.out_dir, 'Catalogo (*.csv);;Todos (*)',
            options=QFileDialog.DontUseNativeDialog)
        if not path:
            return
        try:
            with open(path, encoding='utf-8', errors='replace') as f:
                self.catalog = parseCatalog(f.read())
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, TITLE, str(e))
            return
        self.run()

    def _setBusy(self, on):
        self.busy = on
        for w in (self.b_usgs, self.combo, self.b_png, self.table):
            w.setEnabled(not on)

    def run(self):
        """Every event of the catalog whose arrivals may be in the data."""
        pos = self.position()
        if pos is None or not self.ch()['timed']:
            return
        t0, t1 = self.span()
        self._setBusy(True)
        out = []
        try:
            for i, e in enumerate(self.catalog):
                ev = predict(dict(e), *pos)
                if ev['t'] + ev['tl1'] >= t0 and ev['t'] <= t1:
                    out.append(analyse(self.ch(), ev))
                if i % 5 == 0:
                    self.info.setText('Comparando com o dado: %d de %d sismos...'
                                      % (i + 1, len(self.catalog)))
                    QApplication.processEvents()
        finally:
            self._setBusy(False)
        self.events, self.cur = out, None
        self.showInfo()
        n = [sum(e['rank'] == r for e in out) for r in (2, 1)]
        nd = sum(e['state'] in ('sem dado', 'degraus no dado') for e in out)
        self.info.setText(self.info.text() + '<br><b>%d sismos no periodo: %d visto(s), '
                          '%d possivel(is), %d sem dado ou com degraus</b>'
                          % (len(out), n[0], n[1], nd))
        self.fillTable()

    def fillTable(self):
        rows = [e for e in self.events if e['rank'] or not self.c_seen.isChecked()]
        rows.sort(key=lambda e: (-e['rank'], e['t']))
        self.rows = rows
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.setRowCount(len(rows))

        def db(x):
            return '-' if x is None else '%+.0f dB' % x
        from PyQt5.QtGui import QColor
        for i, e in enumerate(rows):
            for j, t in enumerate((
                    spectro._utc(e['t']).strftime("%Y-%m-%d %H:%M"), "%.1f" % e["mag"],
                    e['state'], e['place'], '%.0f°' % e['delta'], '%.0f km' % e['depth'],
                    db(e['p_db']), db(e['l_db']))):
                it = QTableWidgetItem(t)
                it.setToolTip('%s\n%s prevista: %s\nmargem acima do maior ruido anterior'
                              % (e['place'], e['pname'], spectro._utc(
                                  e['t'] + (e['tp'] or 0)).strftime('%H:%M:%S')))
                if e['rank']:
                    it.setBackground(QColor('#fde3d6' if e['rank'] == 2 else '#e3eefb'))
                self.table.setItem(i, j, it)
        self.table.blockSignals(False)
        if rows:
            self.table.selectRow(0)
        else:
            self.cur = None
            self.fig.clear()
            self.canvas.draw_idle()

    def _rowChosen(self):
        r = self.table.currentRow()
        if self.busy or not 0 <= r < len(getattr(self, 'rows', [])):
            return
        self.cur = self.rows[r]
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            lat, lon = self.position()
            drawEvent(self.fig, self.ch(), self.cur, lat, lon, self.events)
            self.canvas.draw_idle()
        finally:
            QApplication.restoreOverrideCursor()

    def savePng(self):
        if self.cur is None:
            return
        e = self.cur
        name = 'SISMO_M%.1f_%s_%s.png' % (
            e['mag'], spectro._utc(e['t']).strftime('%Y%j_%H%M'), self.ch()['id'])
        try:
            os.makedirs(self.out_dir, exist_ok=True)
        except OSError:
            pass
        path, _ = QFileDialog.getSaveFileName(
            self, 'Salvar PNG do sismo', os.path.join(self.out_dir, name),
            'PNG (*.png)', options=QFileDialog.DontUseNativeDialog)
        if not path:
            return
        if not path.lower().endswith('.png'):
            path += '.png'
        try:
            self.fig.savefig(path, dpi=130)
        except OSError as err:
            QMessageBox.warning(self, TITLE, str(err))
            return
        QMessageBox.information(self, TITLE, 'Salvo:\n%s' % path)

    def closeEvent(self, ev):
        if self.busy:
            ev.ignore()
            return
        super().closeEvent(ev)
