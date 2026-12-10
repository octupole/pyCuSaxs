"""|q|-shell average (review item M1).

CPU tests check the half-spectrum weighting logic against a full complex FFT in NumPy.
The GPU test runs the real kernel and is skipped unless PYCUSAXS_GPU_TESTS=1.
"""
import os

import numpy as np
import pytest

from shell_reference import int_freq, shell_average_full, shell_average_half, slab_density

BIN, QCUT = 0.05, 2.5


def min_nyquist_q(shape, oc):
    """Smallest |q| of a grid point that has an index on an even-n Nyquist plane."""
    ia, ja, ka = np.meshgrid(*(int_freq(n) for n in shape), indexing="ij")
    nyq = np.zeros(ia.shape, bool)
    for a, n in zip((ia, ja, ka), shape):
        if n % 2 == 0:
            nyq |= a == -n // 2
    v = np.stack([ia[nyq], ja[nyq], ka[nyq]], -1)
    return np.sqrt(((2 * np.pi * v @ np.asarray(oc).T) ** 2).sum(-1)).min()


def _avg(s, n):
    m = n > 0
    return s[m] / n[m], m


@pytest.mark.parametrize("shape", [(24, 20, 32), (16, 18, 15), (12, 12, 12)])
@pytest.mark.parametrize("oc", [np.diag([1 / 24, 1 / 20, 1 / 32]),
                                np.array([[1 / 24, 0.0, 0.0], [-0.01, 1 / 20, 0.0], [0.005, 0.004, 1 / 32]])])
def test_fixed_weighting_matches_full_fft(shape, oc):
    rho = slab_density(shape)
    sf, nf = shell_average_full(rho, oc, BIN, QCUT)
    sh, nh = shell_average_half(rho, oc, BIN, QCUT, "fixed")
    if not np.allclose(np.diag(np.diag(oc)), oc):
        # Triclinic cell: a point on an even-n Nyquist plane is its own mirror on the full
        # grid but not in the R2C convention, so the two may bin it differently. That is
        # aliasing, not physics (pyCuSaxs qcut is far below Nyquist); compare below it.
        keep = np.arange(len(nf)) * BIN < 0.9 * min_nyquist_q(shape, oc)
        sf, nf, sh, nh = sf[keep], nf[keep], sh[keep], nh[keep]
    np.testing.assert_allclose(nh, nf)
    af, m = _avg(sf, nf)
    ah, _ = _avg(sh, nh)
    np.testing.assert_allclose(ah, af, rtol=1e-9)


def test_old_weighting_is_wrong_on_a_slab():
    """Documents the bug: the pre-fix scheme gives a different shell average."""
    rho = slab_density()
    oc = np.diag([1 / 24, 1 / 20, 1 / 32])
    sf, nf = shell_average_full(rho, oc, BIN, QCUT)
    so, no = shell_average_half(rho, oc, BIN, QCUT, "old")
    af, m = _avg(sf, nf)
    ao, _ = _avg(so, no)
    assert np.max(np.abs(ao / af - 1)) > 0.05


gpu = pytest.mark.skipif(os.environ.get("PYCUSAXS_GPU_TESTS") != "1",
                         reason="GPU test: set PYCUSAXS_GPU_TESTS=1 (uses the CUDA device)")


@gpu
@pytest.mark.parametrize("shape", [(24, 20, 32), (16, 18, 15)])
def test_gpu_kernel_matches_full_fft(shape):
    """Runs the production calculate_histogram kernel. Fails on the pre-fix kernel
    (same error as test_old_weighting_is_wrong_on_a_slab)."""
    cuda = pytest.importorskip("pycusaxs_cuda")
    rho = slab_density(shape)
    oc = np.diag([1 / shape[0], 1 / shape[1], 1 / shape[2]])
    sf, nf = shell_average_full(rho, oc, BIN, QCUT)
    sg, ng = cuda._shell_average_of_density(rho.ravel().tolist(), *shape,
                                            oc.astype(np.float32).ravel().tolist(), BIN, QCUT)
    sg, ng = np.asarray(sg), np.asarray(ng)
    # float32 |q| on the GPU can move a point that sits on a bin edge; compare totals and averages
    assert ng.sum() == nf.sum()
    af, m = _avg(sf, nf)
    ag, mg = _avg(sg, ng)
    assert np.array_equal(m, mg)
    np.testing.assert_allclose(ag, af, rtol=2e-3)
