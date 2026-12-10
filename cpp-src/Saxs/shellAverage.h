#ifndef SHELLAVERAGE_H
#define SHELLAVERAGE_H
// Host-side test hook for the |q|-shell average (plain C++ header, no CUDA types).
#include <utility>
#include <vector>

/// R2C FFT of a real density (C order, nx*ny*nz), |F|^2, and the production
/// calculate_histogram kernel. oc9 is the 3x3 matrix (row-major) that maps integer
/// frequencies to q/(2 pi), as in saxsKernel. Returns (sum of I per bin, q-point count per bin).
std::pair<std::vector<double>, std::vector<double>>
shellAverageOfDensity(const std::vector<float> &density, int nx, int ny, int nz,
                      const std::vector<float> &oc9, float bin_size, float qcut);

#endif
