#include "CudaSaxsInterface.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include "partialsEngine.h"
#include "shellAverage.h"
#include "Scattering.h"

namespace py = pybind11;

namespace
{

    py::dict run_with_kwargs(
        py::object obj_topology,
        const std::string &topology,
        const std::string &trajectory,
        const std::vector<int> &grid,
        const std::vector<int> &scaled_grid,
        int begin,
        int end,
        int stride,
        const std::string &output,
        int order,
        double scale_factor,
        double bin_size,
        double qcut,
        const std::string &water_model,
        int sodium,
        int chlorine,
        const std::string &simulation)
    {
        try
        {
            // Input validation
            if (grid.empty())
            {
                throw std::invalid_argument("Grid must have at least one dimension");
            }
            if (grid.size() == 1)
            {
                if (grid[0] <= 0)
                {
                    throw std::invalid_argument("Grid dimension must be positive");
                }
            }
            else if (grid.size() == 3)
            {
                if (grid[0] <= 0 || grid[1] <= 0 || grid[2] <= 0)
                {
                    throw std::invalid_argument("Grid dimensions must be positive");
                }
            }
            else
            {
                throw std::invalid_argument("Grid must have either 1 or 3 dimensions (nx, ny, nz)");
            }

            std::vector<int> normalized_grid;
            if (grid.size() == 1)
            {
                normalized_grid = std::vector<int>(3, grid[0]);
            }
            else
            {
                normalized_grid = grid;
            }

            std::vector<int> normalized_scaled_grid;
            if (!scaled_grid.empty())
            {
                if (scaled_grid.size() == 1)
                {
                    if (scaled_grid[0] <= 0)
                    {
                        throw std::invalid_argument("Scaled grid dimension must be positive");
                    }
                    normalized_scaled_grid = std::vector<int>(3, scaled_grid[0]);
                }
                else if (scaled_grid.size() == 3)
                {
                    if (scaled_grid[0] <= 0 || scaled_grid[1] <= 0 || scaled_grid[2] <= 0)
                    {
                        throw std::invalid_argument("Scaled grid dimensions must be positive");
                    }
                    normalized_scaled_grid = scaled_grid;
                }
                else
                {
                    throw std::invalid_argument("Scaled grid must have either 1 or 3 dimensions");
                }
            }

            if (stride <= 0)
            {
                throw std::invalid_argument("Stride must be positive");
            }
            if (order < 1 || order > 8)
            {
                throw std::invalid_argument("Spline order must be between 1 and 8");
            }
            if (bin_size < 0.0)
            {
                throw std::invalid_argument("Bin size must be non-negative");
            }
            if (qcut < 0.0)
            {
                throw std::invalid_argument("Q cutoff must be non-negative");
            }
            if (scale_factor < 0.0)
            {
                throw std::invalid_argument("Scale factor must be non-negative");
            }
            if (normalized_scaled_grid.empty() && scale_factor == 0.0)
            {
                throw std::invalid_argument("Scale factor must be positive when scaled grid is not provided");
            }
            if (begin < 0 || end < 0)
            {
                throw std::invalid_argument("Frame indices must be non-negative");
            }
            if (begin > end)
            {
                throw std::invalid_argument("Begin frame must be less than or equal to end frame");
            }

            CudaSaxsConfig config;

            config.topology_path = topology;
            config.trajectory_path = trajectory;
            config.grid_shape = normalized_grid;
            config.scaled_grid_shape = normalized_scaled_grid;
            config.begin_frame = begin;
            config.end_frame = end;
            config.frame_stride = stride;
            config.output_path = output;
            config.spline_order = order;
            config.scale_factor = static_cast<float>(scale_factor);
            config.bin_size = static_cast<float>(bin_size);
            config.qcut = static_cast<float>(qcut);
            config.water_model = water_model;
            config.sodium_atoms = sodium;
            config.chlorine_atoms = chlorine;
            config.simulation_ensemble = simulation;

            const auto result = run_cuda_saxs(obj_topology, config);

            py::dict response;
            response["summary"] = result.summary;
            response["grid"] = std::vector<int>{result.nx, result.ny, result.nz};
            response["scaled_grid"] = std::vector<int>{result.nnx, result.nny, result.nnz};
            return response;
        }
        catch (const std::invalid_argument &e)
        {
            throw py::value_error(e.what());
        }
        catch (const std::runtime_error &e)
        {
            // Translate C++ runtime_error to Python RuntimeError
            PyErr_SetString(PyExc_RuntimeError, e.what());
            throw py::error_already_set();
        }
        catch (const std::exception &e)
        {
            // Translate generic C++ exceptions to Python RuntimeError
            std::string error_msg = std::string("CuSAXS error: ") + e.what();
            PyErr_SetString(PyExc_RuntimeError, error_msg.c_str());
            throw py::error_already_set();
        }
    }

} // namespace

PYBIND11_MODULE(pycusaxs_cuda, m)
{
    m.doc() = "Pybind11 interface for configuring CuSAXS";

    m.def(
        "run",
        &run_with_kwargs,
        py::arg("obj_topology"),
        py::arg("topology"),
        py::arg("trajectory"),
        py::arg("grid"),
        py::arg("scaled_grid") = std::vector<int>{},
        py::arg("begin") = 0,
        py::arg("end") = 0,
        py::arg("stride") = 1,
        py::arg("output") = std::string{},
        py::arg("order") = 4,
        py::arg("scale_factor") = 1.0,
        py::arg("bin_size") = 0.0,
        py::arg("qcut") = 0.0,
        py::arg("water_model") = std::string{},
        py::arg("sodium") = 0,
        py::arg("chlorine") = 0,
        py::arg("simulation") = std::string{});

    // ---- Partial structure factors S_ab(q), one frame at a time ----
    py::class_<PartialsEngine>(m, "PartialsEngine",
        "Per-frame partial SAXS structure factors on the pyCuSaxs grid.\n"
        "S_ab(q) = <Re[rho_a rho_b^*]> over |q| shells, pairs a<=b in row-major upper-triangle order;\n"
        "I(q) = sum_a F_a^2 S_aa + 2 sum_{a<b} F_a F_b S_ab.")
        .def(py::init<int, int, int, float, int, int, int, int, float, float, int>(),
             py::arg("nx"), py::arg("ny"), py::arg("nz"), py::arg("sigma") = 2.5f,
             py::arg("nnx") = 0, py::arg("nny") = 0, py::arg("nnz") = 0, py::arg("order") = 4,
             py::arg("bin_size") = 0.01f, py::arg("qcut") = 1.0f, py::arg("ngroups") = 1)
        .def_property_readonly("num_bins", &PartialsEngine::numBins)
        .def_property_readonly("num_pairs", &PartialsEngine::numPairs)
        .def_property_readonly("super_grid", &PartialsEngine::superGrid)
        .def("compute",
             [](PartialsEngine &self, py::array_t<float, py::array::c_style | py::array::forcecast> pos,
                py::array_t<int, py::array::c_style | py::array::forcecast> grp,
                py::array_t<float, py::array::c_style | py::array::forcecast> box,
                py::object ff)
             {
                 if (pos.ndim() != 2 || pos.shape(1) != 3)
                     throw std::invalid_argument("positions must be (N,3)");
                 if (grp.ndim() != 1 || grp.shape(0) != pos.shape(0))
                     throw std::invalid_argument("groups must be (N,)");
                 if (box.ndim() != 2 || box.shape(0) != 3 || box.shape(1) != 3)
                     throw std::invalid_argument("box must be (3,3)");
                 std::vector<float> c(pos.data(), pos.data() + pos.size());
                 std::vector<int> g(grp.data(), grp.data() + grp.size());
                 std::vector<std::vector<float>> b(3, std::vector<float>(3));
                 for (int i = 0; i < 3; i++)
                     for (int j = 0; j < 3; j++)
                         b[i][j] = box.at(i, j);
                 std::vector<float> f;
                 if (!ff.is_none())
                 {
                     auto fa = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(ff);
                     f.assign(fa.data(), fa.data() + fa.size());
                 }
                 std::vector<double> part, cnt, qs, it;
                 {
                     py::gil_scoped_release rel;
                     self.computeFrame(c, g, b, f, part, cnt, qs, it);
                 }
                 int nb = self.numBins(), np = self.numPairs();
                 py::array_t<double> P({np, nb});
                 std::copy(part.begin(), part.end(), P.mutable_data());
                 py::dict out;
                 out["partials"] = P;
                 out["counts"] = py::array_t<double>(cnt.size(), cnt.data());
                 out["qsum"] = py::array_t<double>(qs.size(), qs.data());
                 if (!it.empty())
                     out["itot"] = py::array_t<double>(it.size(), it.data());
                 return out;
             },
             py::arg("positions"), py::arg("groups"), py::arg("box"), py::arg("ff") = py::none(),
             "positions (N,3) Angstrom; groups (N,) int in [0,ngroups); box (3,3) Angstrom rows;\n"
             "ff optional (ngroups,9) Cromer-Mann [a1..a4,b1..b4,c] -> also returns 'itot'.\n"
             "Returns dict: partials (npairs,nbins) bin sums, counts, qsum (divide by counts for means).");
    // ---- Test hooks (used by tests/; not part of the user API) ----
    m.def(
        "_shell_average_of_density",
        [](const std::vector<float> &density, int nx, int ny, int nz, const std::vector<float> &oc9,
           float bin_size, float qcut)
        {
            try
            {
                return shellAverageOfDensity(density, nx, ny, nz, oc9, bin_size, qcut);
            }
            catch (const std::invalid_argument &e)
            {
                throw py::value_error(e.what());
            }
        },
        py::arg("density"), py::arg("nx"), py::arg("ny"), py::arg("nz"), py::arg("oc"),
        py::arg("bin_size"), py::arg("qcut"),
        "GPU: R2C FFT of a real density (flattened C order), |F|^2, production |q|-shell histogram.\n"
        "oc: 9 floats, row-major 3x3 matrix mapping integer frequencies to q/(2 pi).\n"
        "Returns (bin sums, bin counts).");
    m.def(
        "_form_factor_coefficients",
        [](const std::string &key)
        {
            try
            {
                return Scattering::getScattering(key);
            }
            catch (const std::invalid_argument &e)
            {
                throw py::value_error(e.what());
            }
        },
        py::arg("element"),
        "Cromer-Mann [a1..a4, b1..b4, c] for an element; ValueError for an unknown key.");
}
