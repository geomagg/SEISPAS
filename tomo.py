"""SW Tomografia (Scholte-wave tomography from ambient noise), steps 1-2:
subarrays of nodes and the cross-correlation of every node pair with the
offset-binned supergather. numpy only (no QGIS).

Files follow the SeaView 'SW Tomografia' layout, so its later steps (pick
of the pairs, QC, section and maps) read what is written here:
  subarray file: '# ...' comments, 'pasta_dados<TAB>folder', then per
      subarray 'subarranjo<TAB>name<TAB>#rrggbb' and one line per node
      'line<TAB>rcv<TAB>x<TAB>y<TAB>file<TAB>trace (0 = first)';
  TOMO/<subarray>/ beside the line files: pares.cseis (both sides of each
      correlation), pares_soma.cseis (C(t) + C(-t)), supergather.cseis
      (offset classes), pares.txt (pair table with QC), parametros.txt.

A line file is a .cseis with one continuous trace per node (e.g. made by
Load Data): line from linenum (else obn_id / 10000, else L<nnnn> in the
name), node from rcv (else obn_id % 10000, else trace number), rec_x/rec_y.
"""
import math
import os
import re
import time
import warnings

import numpy as np

import noise

SUB_COLORS = ('#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd',
              '#8c564b', '#e377c2', '#17becf', '#bcbd22', '#7f7f7f')
TOMO_DIR = 'TOMO'
LINES_DIR = 'LINHAS'


def tomoDir(folder):
    """ TOMO folder for a lines folder: beside it when the lines are in a
    LINHAS folder (DATA/LINHAS -> DATA/TOMO), else inside it. """
    folder = os.path.abspath(folder)
    if os.path.basename(folder).upper() == LINES_DIR:
        folder = os.path.dirname(folder)
    return os.path.join(folder, TOMO_DIR)
NORMS = ('nenhuma', 'one-bit', 'media movel do valor absoluto')
_LINE_IN_NAME = re.compile(r'[Ll](\d{3,5})(?!\d)')


# ---------------------------------------------------------------- lines
def scanLine(path):
    """ dict(line, file, nodes [dict line, rcv, x, y, file, trace, t0],
    fs, ns, warning) of a line .cseis (headers only). """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        tr, fs, h = noise.readCseis(path, mmap=True)
    n, ns = tr.shape
    if n == 0:
        raise ValueError("arquivo sem tracos")
    if 'rec_x' not in h or 'rec_y' not in h:
        raise ValueError("sem os headers rec_x/rec_y")
    if noise.cseisIsRecords(h):
        raise ValueError("arquivo em registros (use Load Data para juntar)")
    def col(k):
        return np.asarray(h[k], float) if k in h else None
    lin, oid, rcv = col('linenum'), col('obn_id'), col('rcv')
    m = _LINE_IN_NAME.search(os.path.basename(path))
    from_name = int(m.group(1)) if m else -1
    t0, _ = noise.traceStartTimes(h)
    if t0 is None:
        t0 = np.zeros(n)
    nodes, lines = [], set()
    for t in range(n):
        if lin is not None and lin[t] > 0:
            ln = int(lin[t])
        elif oid is not None and oid[t] >= 10000:
            ln = int(oid[t] // 10000)
        else:
            ln = from_name
        if ln < 0:
            raise ValueError("linha desconhecida (sem linenum/obn_id e sem "
                             "Lnnnn no nome)")
        if rcv is not None and rcv[t] > 0:
            rc = int(rcv[t])
        elif oid is not None and oid[t] >= 10000:
            rc = int(oid[t] % 10000)
        else:
            rc = t + 1
        lines.add(ln)
        nodes.append(dict(line=ln, rcv=rc, x=float(h['rec_x'][t]),
                          y=float(h['rec_y'][t]), file=os.path.abspath(path),
                          trace=t, t0=float(t0[t])))
    line = nodes[0]['line']
    warn = ''
    if len(lines) > 1:
        warn = "mais de uma linha no arquivo (%s)" % ', '.join(map(str, sorted(lines)))
    nodes.sort(key=lambda d: d['rcv'])
    return dict(line=line, file=os.path.abspath(path), nodes=nodes,
                fs=float(fs), ns=int(ns), warning=warn)


def scanFolder(folder):
    """ (lines sorted by line number, errors [(file, message)]) of the
    .cseis of `folder` (not its subfolders). Lines in more than one file
    and files with the same coordinates as another line get a warning. """
    lines, errs = [], []
    for name in sorted(os.listdir(folder)):
        p = os.path.join(folder, name)
        if not (name.lower().endswith('.cseis') and os.path.isfile(p)):
            continue
        try:
            lines.append(scanLine(p))
        except Exception as e:
            errs.append((p, str(e)))
    count = {}
    for L in lines:
        count[L['line']] = count.get(L['line'], 0) + 1
    coords = {}
    for L in lines:
        w = [L['warning']] if L['warning'] else []
        if count[L['line']] > 1:
            w.append("linha %d em mais de um arquivo" % L['line'])
        sig = tuple(sorted((round(n['x']), round(n['y'])) for n in L['nodes']))
        if sig in coords:
            w.append("coordenadas iguais as da L%d" % coords[sig])
        else:
            coords[sig] = L['line']
        L['warning'] = '; '.join(w)
    lines.sort(key=lambda L: (L['line'], os.path.basename(L['file'])))
    return lines, errs


def nodeTable(lines):
    """ dict (line, rcv) -> node of the lines (first file wins). """
    out = {}
    for L in lines:
        for n in L['nodes']:
            out.setdefault((n['line'], n['rcv']), n)
    return out


# ---------------------------------------------------------------- subarrays
def loadSubarrays(path):
    """ (data folder or None, [dict name, color, keys (list of (line,
    rcv))]) of a subarray file. """
    folder, subs, cur = None, [], None
    with open(path, encoding='utf-8') as fh:
        for ln, s in enumerate(fh, 1):
            s = s.rstrip('\n\r')
            if not s.strip() or s.startswith('#'):
                continue
            t = s.split('\t')
            if t[0] == 'pasta_dados' and len(t) > 1:
                folder = t[1]
                continue
            if t[0] == 'subarranjo':
                color = SUB_COLORS[len(subs) % len(SUB_COLORS)]
                if len(t) > 2 and re.match(r'^#[0-9a-fA-F]{6}$', t[2].strip()):
                    color = t[2].strip()
                cur = dict(name=t[1] if len(t) > 1 else 'S%d' % (len(subs) + 1),
                           color=color, keys=[])
                subs.append(cur)
                continue
            if cur is None or len(t) < 2:
                raise ValueError("linha %d nao reconhecida: %s" % (ln, s))
            try:
                k = (int(t[0]), int(t[1]))
            except ValueError:
                raise ValueError("linha %d: esperado 'linha<TAB>rcv': %s" % (ln, s))
            if k not in cur['keys']:
                cur['keys'].append(k)
    return folder, subs


def saveSubarrays(path, folder, subs, nodes):
    """ Writes the subarray file (nodes = nodeTable, for x, y, file, trace). """
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write("# Tomografia (SeaView): subarranjos de OBNs\n")
        fh.write("# subarranjo<TAB>nome<TAB>cor ; depois uma linha por node: "
                 "linha<TAB>rcv<TAB>x<TAB>y<TAB>arquivo<TAB>traço (0 = primeiro)\n")
        if folder:
            fh.write("pasta_dados\t%s\n" % os.path.abspath(folder))
        for s in subs:
            fh.write("subarranjo\t%s\t%s\n" % (s['name'].replace('\t', ' '), s['color']))
            for k in sorted(s['keys']):
                n = nodes.get(tuple(k))
                if n is None:
                    fh.write("%d\t%d\n" % tuple(k))
                else:
                    fh.write("%d\t%d\t%.2f\t%.2f\t%s\t%d\n" % (
                        k[0], k[1], n['x'], n['y'], n['file'], n['trace']))


def summary(sel):
    """ dict(nodes, lines, aperture, spacing, pairs) of a list of nodes. """
    n = len(sel)
    out = dict(nodes=n, lines=len({d['line'] for d in sel}), aperture=0.0,
               spacing=0.0, pairs=n * (n - 1) // 2)
    if n >= 2:
        xy = np.array([(d['x'], d['y']) for d in sel])
        d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        out['aperture'] = float(d.max())
        np.fill_diagonal(d, np.inf)
        out['spacing'] = float(np.median(d.min(axis=1)))
    return out


# ---------------------------------------------------------------- correlation
DEFAULTS = dict(t0=0.0, t1=0.0, win=600.0, overlap=0.0, fmin=0.1, fmax=1.5,
                norm=1, ram_win=5.0, whiten=True, maxlag=0.0, dx=100.0,
                dmin=0.0, fill=True, max_gap=600.0, min_fold=3,
                qc_cmin=200.0, qc_cmax=5000.0, qc_pad=3.0)


def _bandTaper(f, fmin, fmax):
    """ 1 inside fmin..fmax, cosine to 0 over 10% of the band outside. """
    w = 0.1 * (fmax - fmin)
    g = np.zeros_like(f)
    g[(f >= fmin) & (f <= fmax)] = 1.0
    lo = (f >= fmin - w) & (f < fmin)
    hi = (f > fmax) & (f <= fmax + w)
    if w > 0:
        g[lo] = 0.5 * (1 - np.cos(np.pi * (f[lo] - (fmin - w)) / w))
        g[hi] = 0.5 * (1 + np.cos(np.pi * (f[hi] - fmax) / w))
    return g


def _tukey(n, alpha=0.1):
    w = np.ones(n)
    m = int(alpha * n / 2)
    if m > 0:
        r = 0.5 * (1 - np.cos(np.pi * np.arange(m) / m))
        w[:m], w[-m:] = r, r[::-1]
    return w


def commonTime(sel):
    """ (start, end) [s since 1970, or relative when the files have no
    time] covered by every node of `sel` (their files' fs and ns). """
    fs, ns = {}, {}
    for d in sel:
        if d['file'] not in fs:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                tr, f, _ = noise.readCseis(d['file'], mmap=True)
            fs[d['file']], ns[d['file']] = f, tr.shape[1]
    start = max(d['t0'] for d in sel)
    end = min(d['t0'] + ns[d['file']] / fs[d['file']] for d in sel)
    return start, end, fs


def memAvailable():
    """ Free memory the system can give (bytes; MemAvailable of
    /proc/meminfo), or None where it is unknown. """
    try:
        with open('/proc/meminfo') as fh:
            for ln in fh:
                if ln.startswith('MemAvailable:'):
                    return int(ln.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _gb(x):
    return '%.1f GB' % (x / 1e9)


def correlatePairs(sel, p=None, progress=None, scratch=None):
    """ Cross-correlation of every pair of the nodes `sel` (list of node
    dicts, in subarray order: pair A-B with A before B). p: DEFAULTS
    overrides. Per node and window: demean, taper, band-pass, temporal
    normalization (p['norm'] index of NORMS), whitening; only the band is
    kept. C_AB(tau) = IFFT(mean_w conj(A_w) B_w); tau > 0: B lags A (wave
    from A to B). Windows where a node is all zero are left out of its
    pairs. Returns dict(dt, nl (max lag, samples), pairs [dict a, b, dist,
    azim, two (2 nl + 1), sym (nl + 1), snr, asym, nwin], nwin, win_samples,
    hop, t0, t1, warnings), or None if progress(i, n) returned False.
    With `scratch` (a folder), the pair traces live in temporary files
    there (memmap, not in RAM; res['tmp_files'], removed by cleanup(res)).
    Refuses up front (ValueError) when the memory needed exceeds what the
    system has free. """
    p = dict(DEFAULTS, **(p or {}))
    n = len(sel)
    if n < 2:
        raise ValueError("o subarranjo precisa de pelo menos 2 nodes")
    start, end, fss = commonTime(sel)
    fs_all = set(round(v, 9) for v in fss.values())
    if len(fs_all) > 1:
        raise ValueError("amostragens diferentes entre os arquivos: %s Hz"
                         % ', '.join('%g' % v for v in sorted(fs_all)))
    fs = list(fss.values())[0]
    dt = 1.0 / fs
    warn = []
    t0 = start + max(p['t0'], 0.0)
    t1 = end if p['t1'] <= 0 else min(end, start + p['t1'])
    if t1 - t0 < p['win']:
        raise ValueError("o trecho comum (%.0f s) e menor que a janela (%.0f s)"
                         % (t1 - t0, p['win']))
    xy = np.array([(d['x'], d['y']) for d in sel])
    ia, ib = np.triu_indices(n, 1)
    dist = np.hypot(xy[ib, 0] - xy[ia, 0], xy[ib, 1] - xy[ia, 1])
    azim = np.degrees(np.arctan2(xy[ib, 0] - xy[ia, 0], xy[ib, 1] - xy[ia, 1])) % 360
    maxlag = p['maxlag'] if p['maxlag'] > 0 else dist.max() / 200.0 + 10.0
    nl = int(round(maxlag * fs))
    nw = int(round(p['win'] * fs))
    hop = max(1, int(round(nw * (1 - p['overlap'] / 100.0))))
    nwin = int((round((t1 - t0) * fs) - nw) // hop) + 1
    nfft = 1 << int(math.ceil(math.log2(nw + nl + 1)))
    f = np.fft.rfftfreq(nfft, dt)
    g = _bandTaper(f, p['fmin'], p['fmax'])
    bins = np.flatnonzero(g > 0)
    if not len(bins):
        raise ValueError("nenhuma frequencia na banda %g-%g Hz" % (p['fmin'], p['fmax']))
    gb = g[bins]
    npair, nb = len(ia), len(bins)
    chunk = max(1, min(npair, int(2.5e8 // (nfft * 8))))      # pairs per inverse FFT
    spec = npair * nb * 8                                     # cross-spectra (complex64)
    traces = npair * (3 * nl + 2) * 4                         # two-sided + sym (float32)
    work = chunk * nfft * 8 * 4 + n * (nfft + 2 * nb) * 16 + 3e8
    need = spec + work + (0 if scratch else traces)
    avail = memAvailable()
    limit = 0.8 * avail if avail else 4e9
    if need > limit:
        raise ValueError(
            "Memoria insuficiente: %d nodes = %d pares; precisa de ~%s (espectros "
            "%s = %d pares x %d frequencias%s) e o sistema tem %s livres.\n\n"
            "Use menos nodes (a memoria cresce com o quadrado: metade dos nodes = "
            "1/4 dos pares), banda menor (fmax) ou janela menor; ou feche outros "
            "programas." % (n, npair, _gb(need), _gb(spec), npair, nb,
                            '' if scratch else ' + tracos %s' % _gb(traces),
                            _gb(avail) if avail else '?'))
    S = np.zeros((npair, nb), np.complex64)
    cnt = np.zeros(npair, np.int32)
    row0 = np.concatenate([[0], np.cumsum(np.arange(n - 1, 0, -1))])  # first pair of each A
    taper = _tukey(nw)
    gfull = g
    # memmaps and first sample of each node on the common axis
    maps = {}
    for d in sel:
        if d['file'] not in maps:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                maps[d['file']] = noise.readCseis(d['file'], mmap=True)[0]
    off = [int(round((t0 - d['t0']) * fs)) for d in sel]
    ram = max(1, int(round(p['ram_win'] * fs)))
    for w in range(nwin):
        a0 = w * hop
        U = np.zeros((n, len(bins)), np.complex64)
        ok = np.zeros(n, bool)
        for i, d in enumerate(sel):
            a = off[i] + a0
            u = np.asarray(maps[d['file']][d['trace'], a:a + nw], dtype=float)
            if len(u) < nw or not np.any(u != u[0]):
                continue
            u = (u - u.mean()) * taper
            X = np.fft.rfft(u, nfft) * gfull           # band-pass
            if p['norm']:
                u = np.fft.irfft(X, nfft)[:nw]
                if p['norm'] == 1:
                    u = np.sign(u)
                else:
                    env = np.convolve(np.abs(u), np.ones(ram) / ram, mode='same')
                    u = u / np.maximum(env, 1e-12 * (env.max() or 1))
                X = np.fft.rfft(u * taper, nfft)
            Xb = X[bins]
            if p['whiten']:
                amp = np.convolve(np.abs(Xb), np.ones(9) / 9.0, mode='same')
                Xb = Xb / np.maximum(amp, 1e-12 * (amp.max() or 1))
            U[i] = Xb * gb
            ok[i] = True
        # pairs of A = i are rows row0[i] .. with B = i+1 .. n-1 (triu order);
        # dead rows of U are zero, so they add nothing
        for i in range(n - 1):
            if ok[i]:
                r0, r1 = row0[i], row0[i + 1]
                S[r0:r1] += U[i + 1:] * np.conj(U[i])
                cnt[r0:r1] += ok[i + 1:]
        if progress is not None and progress(w + 1, nwin, 'janelas') is False:
            return None
    tmp = []
    if scratch:
        os.makedirs(scratch, exist_ok=True)
        tmp = [os.path.join(scratch, '.pares_two.tmp.npy'),
               os.path.join(scratch, '.pares_sym.tmp.npy')]
        TWO = np.lib.format.open_memmap(tmp[0], 'w+', np.float32, (npair, 2 * nl + 1))
        SYM = np.lib.format.open_memmap(tmp[1], 'w+', np.float32, (npair, nl + 1))
    else:
        TWO = np.empty((npair, 2 * nl + 1), np.float32)
        SYM = np.empty((npair, nl + 1), np.float32)
    snr = np.zeros(npair)
    asym = np.zeros(npair)
    lag = np.arange(nl + 1) * dt
    lo = np.maximum(dist / p['qc_cmax'] - p['qc_pad'], 0.0)
    hi = dist / p['qc_cmin'] + p['qc_pad']
    for c0 in range(0, npair, chunk):                 # inverse FFT in blocks
        c1 = min(npair, c0 + chunk)
        full = np.zeros((c1 - c0, nfft // 2 + 1), np.complex64)
        full[:, bins] = S[c0:c1] / np.maximum(cnt[c0:c1], 1)[:, None]
        cc = np.fft.irfft(full, nfft, axis=1)
        del full
        two = np.concatenate([cc[:, nfft - nl:], cc[:, :nl + 1]], axis=1)
        del cc
        pos = two[:, nl:]
        neg = two[:, nl::-1]
        sym = pos + neg
        for j in range(c1 - c0):
            k = c0 + j
            sig = (lag >= lo[k]) & (lag <= hi[k])
            after = lag > hi[k]
            ms = np.abs(sym[j]).max()
            sm = sym[j] / ms if ms > 0 else sym[j]
            if sig.any() and after.sum() > 2:
                r = np.sqrt(np.mean(sm[after] ** 2))
                snr[k] = float(np.abs(sm[sig]).max() / r) if r > 0 else 0.0
            ep = float(np.sum(pos[j][sig] ** 2))
            en = float(np.sum(neg[j][sig] ** 2))
            asym[k] = (ep - en) / (ep + en) if ep + en > 0 else 0.0
        m2 = np.abs(two).max(axis=1)
        ms = np.abs(sym).max(axis=1)
        TWO[c0:c1] = two / np.where(m2 > 0, m2, 1.0)[:, None]
        SYM[c0:c1] = sym / np.where(ms > 0, ms, 1.0)[:, None]
        del two, pos, neg, sym
        if progress is not None and progress(c1, npair, 'pares') is False:
            return _drop(tmp)
    del S
    pairs = [dict(k=k, a=int(ia[k]), b=int(ib[k]), dist=float(dist[k]),
                  azim=float(azim[k]), two=TWO[k], sym=SYM[k], snr=float(snr[k]),
                  asym=float(asym[k]), nwin=int(cnt[k])) for k in range(npair)]
    if (cnt == 0).any():
        warn.append("%d par(es) sem nenhuma janela com os dois nodes vivos"
                    % int((cnt == 0).sum()))
    pairs.sort(key=lambda q: q['dist'])
    return dict(dt=dt, nl=nl, pairs=pairs, nwin=nwin, win_samples=nw, hop=hop,
                t0=t0, t1=t1, start=start, maxlag=maxlag, warnings=warn,
                tmp_files=tmp)


def _drop(files):
    for f in files:
        try:
            os.remove(f)
        except OSError:
            pass
    return None


def cleanup(res):
    """ Removes the temporary trace files of correlatePairs(scratch=...). """
    if res:
        _drop(res.get('tmp_files', []))


def supergather(res, p=None):
    """ The summed correlations stacked (mean) in offset classes of width
    dx from 0 to the largest distance: dict(traces (nc, nl + 1), offset
    (class centres), off_min, fold, interp, warnings). Classes with fewer
    than min_fold pairs are empty; with fill, empty classes between two
    filled ones at most max_gap apart are linearly interpolated. """
    p = dict(DEFAULTS, **(p or {}))
    dx = p['dx']
    pr = [q for q in res['pairs'] if q['dist'] >= p['dmin'] and q['nwin'] > 0]
    nl = res['nl']
    if not pr:
        raise ValueError("nenhum par para o supergather")
    nc = int(math.floor(max(q['dist'] for q in pr) / dx)) + 1
    acc = np.zeros((nc, nl + 1))
    fold = np.zeros(nc, int)
    for q in pr:
        k = int(q['dist'] // dx)
        acc[k] += q['sym']
        fold[k] += 1
    warn = []
    low = (fold > 0) & (fold < p['min_fold'])
    if low.any():
        warn.append("%d classe(s) de offset com menos de %d pares tratadas como "
                    "vazias" % (int(low.sum()), p['min_fold']))
    good = fold >= p['min_fold']
    tr = np.zeros_like(acc)
    tr[good] = acc[good] / fold[good][:, None]
    fold = np.where(good, fold, 0)
    interp = np.zeros(nc, bool)
    if p['fill']:
        idx = np.flatnonzero(good)
        for a, b in zip(idx, idx[1:]):
            if b - a > 1 and (b - a) * dx <= p['max_gap']:
                for k in range(a + 1, b):
                    w = (k - a) / float(b - a)
                    tr[k] = (1 - w) * tr[a] + w * tr[b]
                    interp[k] = True
    return dict(traces=tr.astype(np.float32), offset=(np.arange(nc) + 0.5) * dx,
                off_min=np.arange(nc) * dx, fold=fold, interp=interp,
                warnings=warn)


PAIR_HEADERS = [('time_samp1', 'i', 'Absolute time of first sample [s], seconds since 01-Jan-1970'),
                ('time_samp1_us', 'i', 'Absolute time of first sample [us], fraction'),
                ('trcno', 'i', 'Numero do traco (par, ordem de distancia)'),
                ('line_a', 'i', 'Linha do node A'), ('rcv_a', 'i', 'Receptor do node A'),
                ('line_b', 'i', 'Linha do node B'), ('rcv_b', 'i', 'Receptor do node B'),
                ('sou_x', 'd', 'X do node A'), ('sou_y', 'd', 'Y do node A'),
                ('rec_x', 'd', 'X do node B'), ('rec_y', 'd', 'Y do node B'),
                ('cmp_x', 'd', 'X do ponto medio'), ('cmp_y', 'd', 'Y do ponto medio'),
                ('offset', 'd', 'Distancia A-B [m]'),
                ('azim', 'f', 'Azimute A->B [graus, horario a partir do norte]'),
                ('snr', 'f', 'Razao sinal/ruido (QC)'),
                ('asym', 'f', 'Assimetria causal x acausal (E+ - E-)/(E+ + E-)'),
                ('nwin', 'i', 'Janelas empilhadas'),
                ('delay_time', 'f', 'Tempo da primeira amostra [ms] (lag)'),
                ('nsamp', 'i', 'Number of live samples'),
                ('sampint_us', 'i', 'Sample interval [us]')]
SUPER_HEADERS = [('time_samp1', 'i', 'Absolute time of first sample [s], seconds since 01-Jan-1970'),
                 ('time_samp1_us', 'i', 'Absolute time of first sample [us], fraction'),
                 ('trcno', 'i', 'Numero do traco (classe de offset)'),
                 ('offset', 'd', 'Centro da classe de offset [m]'),
                 ('fold', 'i', 'Numero de pares empilhados'),
                 ('off_min', 'd', 'Inicio da classe [m]'),
                 ('interp', 'i', '1 = classe vazia preenchida por interpolacao'),
                 ('nsamp', 'i', 'Number of live samples'),
                 ('sampint_us', 'i', 'Sample interval [us]')]


def write(folder, res, sg, sel, p, sub_name, sub_file):
    """ Writes pares.cseis, pares_soma.cseis, supergather.cseis, pares.txt
    and parametros.txt in `folder` (created). """
    p = dict(DEFAULTS, **(p or {}))
    os.makedirs(folder, exist_ok=True)
    fs = 1.0 / res['dt']
    nl = res['nl']
    heads = []
    for t, q in enumerate(res['pairs'], 1):
        A, B = sel[q['a']], sel[q['b']]
        heads.append(dict(trcno=t, line_a=A['line'], rcv_a=A['rcv'],
                          line_b=B['line'], rcv_b=B['rcv'], sou_x=A['x'],
                          sou_y=A['y'], rec_x=B['x'], rec_y=B['y'],
                          cmp_x=0.5 * (A['x'] + B['x']), cmp_y=0.5 * (A['y'] + B['y']),
                          offset=q['dist'], azim=q['azim'], snr=q['snr'],
                          asym=q['asym'], nwin=q['nwin']))
    h2 = [dict(h, delay_time=-1000.0 * nl / fs) for h in heads]
    for name, hh, key, ns in (('pares.cseis', h2, 'two', 2 * nl + 1),
                              ('pares_soma.cseis', heads, 'sym', nl + 1)):
        out = noise.createCseis(os.path.join(folder, name), len(hh), ns, fs, hh,
                                PAIR_HEADERS)
        for t, q in enumerate(res['pairs']):      # trace by trace: no copy in RAM
            out[t] = q[key]
        out.flush()
        del out
    sh = [dict(trcno=k + 1, offset=sg['offset'][k], fold=int(sg['fold'][k]),
               off_min=sg['off_min'][k], interp=int(sg['interp'][k]))
          for k in range(len(sg['fold']))]
    noise.writeCseis(os.path.join(folder, 'supergather.cseis'), sg['traces'], fs, sh,
                     SUPER_HEADERS)
    with open(os.path.join(folder, 'pares.txt'), 'w', encoding='utf-8') as fh:
        fh.write("# par\tlinha_a\trcv_a\tlinha_b\trcv_b\tdist_m\tazim_graus\tsnr\tasym\tjanelas\n")
        for h in heads:
            fh.write("%d\t%d\t%d\t%d\t%d\t%.1f\t%.1f\t%.2f\t%.3f\t%d\n" % (
                h['trcno'], h['line_a'], h['rcv_a'], h['line_b'], h['rcv_b'],
                h['offset'], h['azim'], h['snr'], h['asym'], h['nwin']))
    norm = NORMS[p['norm']] + (' %g s' % p['ram_win'] if p['norm'] == 2 else '')
    rows = [('subarranjo', sub_name),
            ('arquivo_subarranjos', os.path.abspath(sub_file) if sub_file else ''),
            ('programa', 'SEISPAS'),
            ('nodes', len(sel)), ('pares', len(res['pairs'])),
            ('dt_s', '%g' % res['dt']),
            ('inicio_utc', time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(res['t0']))),
            ('trecho_s', '%g\t%g' % (res['t0'] - res['start'], res['t1'] - res['start'])),
            ('janela_s', '%g' % p['win']), ('sobreposicao_pct', '%g' % p['overlap']),
            ('janelas', res['nwin']), ('fmin_hz', '%g' % p['fmin']),
            ('fmax_hz', '%g' % p['fmax']), ('normalizacao', norm),
            ('branqueamento', 'sim' if p['whiten'] else 'nao'),
            ('lag_max_s', '%g' % (nl / fs)), ('classe_offset_m', '%g' % p['dx']),
            ('dist_min_m', '%g' % p['dmin']),
            ('preencher_vazias', ('sim, buracos ate %g m, fold minimo %d'
                                  % (p['max_gap'], p['min_fold'])) if p['fill'] else 'nao'),
            ('qc_cmin', '%g' % p['qc_cmin']), ('qc_cmax', '%g' % p['qc_cmax']),
            ('qc_folga_s', '%g' % p['qc_pad'])]
    with open(os.path.join(folder, 'parametros.txt'), 'w', encoding='utf-8') as fh:
        for k, v in rows:
            fh.write("%s\t%s\n" % (k, v))
        for s in res['warnings'] + sg['warnings']:
            fh.write("aviso\t%s\n" % s)
