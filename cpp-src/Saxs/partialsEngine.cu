#include "partialsEngine.h"
#include "saxsDeviceKernels.cuh"
#include "BSpmod.h"
#include "Parameters.h"
#include "Ftypedefs.h"
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <limits>

namespace
{
    // Same 2/3/5/7-smooth size search as saxsKernel::findClosestProduct.
    bool isSmooth(long long m)
    {
        for (int p : {2, 3, 5, 7})
            while (m % p == 0)
                m /= p;
        return m == 1;
    }

    /// One thread per half-grid point: histogram Re[rho_a rho_b^*] * bspline-modulus
    /// for all pairs a<=b, plus counts, sum|q| and (optionally) |tot|^2.
    /// The (i,j,k) + (-i,-j,k) folding and weights follow calculate_histogram().
    __global__ void pairHistKernel(const cuFloatComplex *rho, const cuFloatComplex *tot,
                                   const float *modX, const float *modY, const float *modZ,
                                   const float *oc, int nx, int ny, int nz, int ngroups,
                                   float bin_size, float qcut, int num_bins,
                                   double *part, double *cnt, double *qsum, double *itot)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        int j = blockIdx.y * blockDim.y + threadIdx.y;
        int k = blockIdx.z * blockDim.z + threadIdx.z;
        int npz = nz / 2 + 1;
        if (i >= nx || j >= ny || k >= npz)
            return;
        int nfx = (nx % 2 == 0) ? nx / 2 : nx / 2 + 1;
        int nfy = (ny % 2 == 0) ? ny / 2 : ny / 2 + 1;
        int nfz = (nz % 2 == 0) ? nz / 2 : nz / 2 + 1;
        int ia = (i < nfx) ? i : i - nx;
        int ja = (j < nfy) ? j : j - ny;
        int ka = (k < nfz) ? k : k - nz;
        int ib = i == 0 ? 0 : nx - i;
        int jb = j == 0 ? 0 : ny - j;
        float m1 = 2.0f * (float)M_PI * (oc[XX * DIM + XX] * ia + oc[XX * DIM + YY] * ja + oc[XX * DIM + ZZ] * ka);
        float m2 = 2.0f * (float)M_PI * (oc[YY * DIM + XX] * ia + oc[YY * DIM + YY] * ja + oc[YY * DIM + ZZ] * ka);
        float m3 = 2.0f * (float)M_PI * (oc[ZZ * DIM + XX] * ia + oc[ZZ * DIM + YY] * ja + oc[ZZ * DIM + ZZ] * ka);
        float mw = sqrtf(m1 * m1 + m2 * m2 + m3 * m3);
        if (mw > qcut)
            return;
        int h0 = static_cast<int>(mw / bin_size);
        if (h0 < 0 || h0 >= num_bins)
            return;
        bool origin = (i == 0 && j == 0 && k == 0);
        size_t half = (size_t)nx * ny * npz;
        size_t idx = k + (size_t)j * npz + (size_t)i * npz * ny;
        size_t idb = k + (size_t)jb * npz + (size_t)ib * npz * ny;
        double b0 = (double)modX[i] * modY[j] * modZ[k];
        double b1 = (double)modX[ib] * modY[jb] * modZ[k];
        double w = origin ? 1.0 : 2.0;
        atomicAdd(&cnt[h0], w);
        atomicAdd(&qsum[h0], w * mw);
        int p = 0;
        for (int a = 0; a < ngroups; a++)
        {
            cuFloatComplex ra0 = rho[a * half + idx], ra1 = rho[a * half + idb];
            for (int b = a; b < ngroups; b++, p++)
            {
                cuFloatComplex rb0 = rho[b * half + idx], rb1 = rho[b * half + idb];
                double v = b0 * ((double)ra0.x * rb0.x + (double)ra0.y * rb0.y);
                if (!origin)
                    v += b1 * ((double)ra1.x * rb1.x + (double)ra1.y * rb1.y);
                atomicAdd(&part[(size_t)p * num_bins + h0], v);
            }
        }
        if (tot != nullptr)
        {
            cuFloatComplex t0 = tot[idx], t1 = tot[idb];
            double v = b0 * ((double)t0.x * t0.x + (double)t0.y * t0.y);
            if (!origin)
                v += b1 * ((double)t1.x * t1.x + (double)t1.y * t1.y);
            atomicAdd(&itot[h0], v);
        }
    }
}

long long PartialsEngine::closestSmooth(int n, float sigma)
{
    long long target = std::llround(n * sigma), best = target, bestd = std::numeric_limits<long long>::max();
    for (long long m = 1; m <= 2 * target; m++)
        if (isSmooth(m) && std::llabs(m - target) < bestd)
        {
            bestd = std::llabs(m - target);
            best = m;
        }
    return best;
}

PartialsEngine::PartialsEngine(int nx_, int ny_, int nz_, float sigma, int nnx_, int nny_, int nnz_,
                               int order_, float bin_size_, float qcut_, int ngroups_)
    : nx(nx_), ny(ny_), nz(nz_), order(order_), ngroups(ngroups_), bin_size(bin_size_), qcut(qcut_)
{
    if (ngroups < 1 || nx < 8 || ny < 8 || nz < 8 || bin_size <= 0 || qcut <= 0)
        throw std::invalid_argument("PartialsEngine: bad parameters");
    nnx = nnx_ > 0 ? nnx_ : (int)closestSmooth(nx, sigma);
    nny = nny_ > 0 ? nny_ : (int)closestSmooth(ny, sigma);
    nnz = nnz_ > 0 ? nnz_ : (int)closestSmooth(nz, sigma);
    npairs = ngroups * (ngroups + 1) / 2;
    num_bins = static_cast<int>(qcut / bin_size) + 1;
    size_t half = (size_t)nnx * nny * (nnz / 2 + 1);
    d_grid.resize((size_t)nx * ny * nz);
    d_gridSup.resize((size_t)nnx * nny * nnz);
    d_rho.resize(half * ngroups);
    d_tot.resize(half);
    d_part.resize((size_t)npairs * num_bins);
    d_cnt.resize(num_bins);
    d_qsum.resize(num_bins);
    d_itot.resize(num_bins);
    BSpline::BSpmod bsp(nnx, nny, nnz);
    d_modX = thrust::host_vector<float>(bsp.ModX().begin(), bsp.ModX().end());
    d_modY = thrust::host_vector<float>(bsp.ModY().begin(), bsp.ModY().end());
    d_modZ = thrust::host_vector<float>(bsp.ModZ().begin(), bsp.ModZ().end());
    if (cufftPlan3d(&plan, nnx, nny, nnz, CUFFT_R2C) != CUFFT_SUCCESS)
        throw std::runtime_error("PartialsEngine: cufftPlan3d failed");
}

PartialsEngine::~PartialsEngine()
{
    if (plan)
        cufftDestroy(plan);
}

void PartialsEngine::computeFrame(const std::vector<float> &coords, const std::vector<int> &group,
                                  const std::vector<std::vector<float>> &box, const std::vector<float> &ff,
                                  std::vector<double> &partials, std::vector<double> &counts,
                                  std::vector<double> &qsum, std::vector<double> &itot)
{
    const size_t N = group.size();
    if (coords.size() != 3 * N)
        throw std::invalid_argument("coords must be N*3");
    const bool withTot = !ff.empty();
    if (withTot && ff.size() != (size_t)9 * ngroups)
        throw std::invalid_argument("ff must be ngroups*9 floats");

    // inverse box (same formulas as Cell::calculateMatrices, upper-triangular convention)
    float co[3][3];
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++)
            co[a][b] = box[a][b];
    float oc[3][3] = {{0}};
    oc[0][0] = 1.0f / co[0][0];
    oc[0][1] = -co[0][1] / (co[0][0] * co[1][1]);
    oc[0][2] = (co[0][1] * co[1][2] - co[0][2] * co[1][1]) / (co[0][0] * co[1][1] * co[2][2]);
    oc[1][1] = 1.0f / co[1][1];
    oc[1][2] = -co[1][2] / (co[1][1] * co[2][2]);
    oc[2][2] = 1.0f / co[2][2];
    thrust::host_vector<float> h_oc(9), h_ocs(9);
    float mySigma = (float)nx / (float)nnx; // as in runPKernel (uses x ratio for all axes)
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++)
        {
            h_oc[a * 3 + b] = oc[a][b];
            h_ocs[a * 3 + b] = mySigma * oc[a][b];
        }
    thrust::device_vector<float> d_oc = h_oc, d_ocs = h_ocs;

    const int T = 256;
    size_t half = (size_t)nnx * nny * (nnz / 2 + 1);
    dim3 blk(8, 8, 8);
    dim3 g0((nx + 7) / 8, (ny + 7) / 8, (nz + 7) / 8);
    dim3 gR((nnx + 7) / 8, (nny + 7) / 8, (nnz + 7) / 8);
    dim3 gH((nnx + 7) / 8, (nny + 7) / 8, (nnz / 2 + 1 + 7) / 8);
    int mx = static_cast<int>(SHELL * nx / 2), my = static_cast<int>(SHELL * ny / 2), mz = static_cast<int>(SHELL * nz / 2);

    thrust::fill(d_tot.begin(), d_tot.end(), make_cuComplex(0.f, 0.f));
    for (int a = 0; a < ngroups; a++)
    {
        thrust::host_vector<float> h_p;
        for (size_t i = 0; i < N; i++)
            if (group[i] == a)
            {
                h_p.push_back(coords[3 * i]);
                h_p.push_back(coords[3 * i + 1]);
                h_p.push_back(coords[3 * i + 2]);
            }
        int np = (int)(h_p.size() / 3);
        cuFloatComplex *rho_a = thrust::raw_pointer_cast(d_rho.data()) + (size_t)a * half;
        if (np == 0)
        {
            thrust::fill(d_rho.begin() + a * half, d_rho.begin() + (a + 1) * half, make_cuComplex(0.f, 0.f));
            continue;
        }
        thrust::device_vector<float> d_p = h_p;
        thrust::fill(d_grid.begin(), d_grid.end(), 0.f);
        rhoCartKernel<<<(np + T - 1) / T, T>>>(thrust::raw_pointer_cast(d_p.data()), thrust::raw_pointer_cast(d_oc.data()),
                                                thrust::raw_pointer_cast(d_grid.data()), order, np, nx, ny, nz);
        thrust::device_vector<float> d_dens(1, 0.f);
        thrust::device_vector<int> d_count(1, 0);
        paddingKernel<<<g0, blk>>>(thrust::raw_pointer_cast(d_grid.data()), nx, ny, nz, mx, my, mz,
                                   thrust::raw_pointer_cast(d_dens.data()), thrust::raw_pointer_cast(d_count.data()));
        float dens = d_dens[0], cnt = (float)(int)d_count[0];
        float myDens = cnt > 0 ? dens / cnt : 0.f;
        superDensityKernel<<<gR, blk>>>(thrust::raw_pointer_cast(d_grid.data()), thrust::raw_pointer_cast(d_gridSup.data()),
                                        myDens, nx, ny, nz, nnx, nny, nnz);
        if (cufftExecR2C(plan, thrust::raw_pointer_cast(d_gridSup.data()), rho_a) != CUFFT_SUCCESS)
            throw std::runtime_error("cufftExecR2C failed");
        if (withTot)
        {
            thrust::device_vector<float> d_sc(ff.begin() + 9 * a, ff.begin() + 9 * (a + 1));
            thrust::device_vector<float> d_nat(1, 0.f);
            scatterKernel<<<gH, blk>>>(rho_a, thrust::raw_pointer_cast(d_tot.data()), thrust::raw_pointer_cast(d_ocs.data()),
                                       thrust::raw_pointer_cast(d_sc.data()), nnx, nny, nnz, qcut,
                                       thrust::raw_pointer_cast(d_nat.data()));
        }
    }
    thrust::fill(d_part.begin(), d_part.end(), 0.0);
    thrust::fill(d_cnt.begin(), d_cnt.end(), 0.0);
    thrust::fill(d_qsum.begin(), d_qsum.end(), 0.0);
    thrust::fill(d_itot.begin(), d_itot.end(), 0.0);
    pairHistKernel<<<gH, blk>>>(thrust::raw_pointer_cast(d_rho.data()),
                                withTot ? thrust::raw_pointer_cast(d_tot.data()) : nullptr,
                                thrust::raw_pointer_cast(d_modX.data()), thrust::raw_pointer_cast(d_modY.data()),
                                thrust::raw_pointer_cast(d_modZ.data()), thrust::raw_pointer_cast(d_ocs.data()),
                                nnx, nny, nnz, ngroups, bin_size, qcut, num_bins,
                                thrust::raw_pointer_cast(d_part.data()), thrust::raw_pointer_cast(d_cnt.data()),
                                thrust::raw_pointer_cast(d_qsum.data()), thrust::raw_pointer_cast(d_itot.data()));
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("PartialsEngine CUDA error: ") + cudaGetErrorString(err));
    partials.assign(d_part.size(), 0.0);
    thrust::copy(d_part.begin(), d_part.end(), partials.begin());
    counts.assign(num_bins, 0.0);
    thrust::copy(d_cnt.begin(), d_cnt.end(), counts.begin());
    qsum.assign(num_bins, 0.0);
    thrust::copy(d_qsum.begin(), d_qsum.end(), qsum.begin());
    itot.clear();
    if (withTot)
    {
        itot.assign(num_bins, 0.0);
        thrust::copy(d_itot.begin(), d_itot.end(), itot.begin());
    }
}
