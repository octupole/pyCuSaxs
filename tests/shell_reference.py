"""NumPy references for the |q|-shell average of pyCuSaxs (CPU only).

* ``shell_average_full``: full complex FFT, every q point counted once. This is the
  definition the GPU code must reproduce.
* ``shell_average_half(..., scheme)``: emulation, on the R2C half spectrum that cuFFT
  stores, of the weighting done by ``calculate_histogram`` in
  ``cpp-src/Saxs/saxsDeviceKernels.cu``: ``"fixed"`` is the current kernel,
  ``"old"`` the pre-fix kernel (adds I(i,j,k) + I(-i,-j,k) with count 2 for every point,
  so the k_z = 0 and Nyquist planes are counted twice).

Convention, as in the kernel: integer frequency ia = i for i < nf, else i - n
(nf = n/2 for even n, n//2 + 1 for odd n), and q = 2 pi * oc @ (ia, ja, ka).
"""
import numpy as np


def int_freq(n):
    return np.rint(np.fft.fftfreq(n) * n).astype(int)


def _qmag(oc, ia, ja, ka):
    oc = np.asarray(oc, dtype=np.float64).reshape(3, 3)
    v = np.stack(np.broadcast_arrays(ia, ja, ka), axis=-1).astype(np.float64)
    q = 2.0 * np.pi * v @ oc.T
    return np.sqrt((q ** 2).sum(-1))


def _bin(qm, vals, wts, bin_size, qcut):
    nb = int(qcut / bin_size) + 1
    sel = qm <= qcut
    h = np.floor(qm[sel] / bin_size).astype(int)
    ok = (h >= 0) & (h < nb)
    s = np.bincount(h[ok], weights=vals[sel][ok], minlength=nb)
    n = np.bincount(h[ok], weights=wts[sel][ok], minlength=nb)
    return s, n


def shell_average_full(rho, oc, bin_size, qcut):
    nx, ny, nz = rho.shape
    I = np.abs(np.fft.fftn(rho.astype(np.float64))) ** 2
    ia, ja, ka = np.meshgrid(int_freq(nx), int_freq(ny), int_freq(nz), indexing="ij")
    qm = _qmag(oc, ia, ja, ka)
    return _bin(qm.ravel(), I.ravel(), np.ones(I.size), bin_size, qcut)


def shell_average_half(rho, oc, bin_size, qcut, scheme="fixed"):
    nx, ny, nz = rho.shape
    I = np.abs(np.fft.rfftn(rho.astype(np.float64))) ** 2  # (nx, ny, nz//2+1), cuFFT R2C layout
    npz = nz // 2 + 1
    ia, ja, ka = np.meshgrid(int_freq(nx), int_freq(ny), int_freq(nz)[:npz], indexing="ij")
    # the kernel uses ka = k - nz for k >= nf; for even nz the Nyquist plane is ka = -nz/2
    qm = _qmag(oc, ia, ja, ka)
    k = np.arange(npz)[None, None, :]
    if scheme == "fixed":
        w = np.where((k == 0) | (2 * k == nz), 1.0, 2.0) * np.ones_like(I)
        vals = w * I
    elif scheme == "old":
        ib = (-np.arange(nx)) % nx
        jb = (-np.arange(ny)) % ny
        mirror = I[ib][:, jb, :]
        origin = np.zeros_like(I, dtype=bool)
        origin[0, 0, 0] = True
        vals = np.where(origin, I, I + mirror)
        w = np.where(origin, 1.0, 2.0)
    else:
        raise ValueError(scheme)
    return _bin(qm.ravel(), vals.ravel(), w.ravel(), bin_size, qcut)


def slab_density(shape=(24, 20, 32), seed=0):
    """Membrane-like slab: two Gaussian 'leaflet' peaks along z, a dip at the midplane,
    lateral noise; the normal is along z, the worst case for the k_z = 0 plane."""
    rng = np.random.default_rng(seed)
    nx, ny, nz = shape
    z = np.arange(nz) - nz / 2
    prof = np.exp(-((z - 5) / 1.8) ** 2) + np.exp(-((z + 5) / 1.8) ** 2) - 0.4 * np.exp(-(z / 2.0) ** 2)
    rho = np.broadcast_to(prof, shape).copy()
    rho += 0.15 * rng.standard_normal(shape) * (np.abs(z) < 9)
    return rho.astype(np.float32)
