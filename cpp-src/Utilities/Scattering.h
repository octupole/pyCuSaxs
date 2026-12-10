#ifndef SCATTERING_H
#define SCATTERING_H
#include <string>
#include <vector>
#include <cmath>
#include <map>
#include <stdexcept>

#pragma once

class Scattering
{
public:
    /// Cromer-Mann coefficients [a1..a4, b1..b4, c] of a chemical element.
    /// Throws std::invalid_argument naming the key if it is not in the table: an empty
    /// vector would make the GPU read the coefficients out of bounds.
    static std::vector<float> getScattering(const std::string &str)
    {
        auto it = it1992.find(str);
        if (it == it1992.end())
            throw std::invalid_argument(
                "Scattering::getScattering: no form factor for atom type '" + str +
                "'. Keys must be chemical element symbols (e.g. C, N, O, H). "
                "Coarse-grained beads, virtual sites and atoms without an element are not supported here.");
        const auto &myvec = it->second;
        std::vector<float> vec;
        for (auto v0 : myvec)
        {
            for (auto v1 : v0)
            {
                vec.push_back(v1);
            }
        }
        if (vec.size() != 9)
            throw std::logic_error("Scattering::getScattering: table entry '" + str + "' does not have 9 coefficients");
        return vec;
    }
    static bool hasElement(const std::string &str) { return it1992.count(str) != 0; }

private:
    Scattering() {};
    ~Scattering() {};
    static std::map<std::string, std::vector<std::vector<float>>> it1992;
};

#endif