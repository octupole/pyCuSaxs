/**
 * @file partialsEngine.h
 * @brief Per-frame SAXS partial structure factors S_ab(q) on the pyCuSaxs grid.
 *
 * Uses the same pipeline as saxsKernel::runPKernel (B-spline spreading on the
 * nx*ny*nz cell grid, padding with the border density, embedding in the
 * nnx*nny*nnz supercell, R2C FFT, B-spline modulus correction, |q| histogram)
 * but keeps the transformed density of every particle group a:
 *
 *   rho_a(q) = sum_{i in a} exp(i q.r_i)                  (no form factor)
 *   S_ab(q)  = < Re[rho_a(q) rho_b(q)^*] >_{|q| shell}     (a <= b)
 *
 * so that, for any form factors F_a(q),
 *   I(q) = sum_a F_a^2 S_aa + 2 sum_{a<b} F_a F_b S_ab.
 *
 * If 9-float Cromer-Mann coefficients are supplied for every group, the
 * total I(q) = < |sum_a F_a(q) rho_a(q)|^2 > is also returned, computed exactly
 * as in runPKernel (form factor applied per grid point).
 */
#ifndef PARTIALSENGINE_H
#define PARTIALSENGINE_H
#include <vector>
#include <cufft.h>
#include <cuComplex.h>
#include <thrust/device_vector.h>

class PartialsEngine
{
public:
    /// nx,ny,nz: cell grid; sigma: supercell scale (nnx ~ sigma*nx, 2/3/5/7-smooth);
    /// nnx<=0 -> computed from sigma. ngroups: number of particle groups.
    PartialsEngine(int nx, int ny, int nz, float sigma, int nnx, int nny, int nnz,
                   int order, float bin_size, float qcut, int ngroups);
    ~PartialsEngine();

    /// coords: N*3 (Angstrom), group: N (0..ngroups-1), box: 3x3 row vectors (Angstrom),
    /// ff: ngroups*9 Cromer-Mann coefficients or empty.
    /// Outputs (all length num_bins, or npairs*num_bins for partials):
    ///   partials, counts, qsum (sum of |q| per bin), itot (empty if ff empty).
    void computeFrame(const std::vector<float> &coords, const std::vector<int> &group,
                      const std::vector<std::vector<float>> &box, const std::vector<float> &ff,
                      std::vector<double> &partials, std::vector<double> &counts,
                      std::vector<double> &qsum, std::vector<double> &itot);

    int numBins() const { return num_bins; }
    int numPairs() const { return npairs; }
    std::vector<int> superGrid() const { return {nnx, nny, nnz}; }

private:
    int nx, ny, nz, nnx, nny, nnz, order, ngroups, npairs, num_bins;
    float bin_size, qcut;
    cufftHandle plan{0};
    thrust::device_vector<float> d_grid, d_gridSup, d_modX, d_modY, d_modZ;
    thrust::device_vector<cuFloatComplex> d_rho;   // ngroups * nnx*nny*nnpz
    thrust::device_vector<cuFloatComplex> d_tot;   // nnx*nny*nnpz
    thrust::device_vector<double> d_part, d_cnt, d_qsum, d_itot;
    static long long closestSmooth(int n, float sigma);
};
#endif
