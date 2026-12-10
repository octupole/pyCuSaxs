"""Form-factor lookup (review items M2 and M3). CPU only: no GPU kernel is launched."""
import importlib.util
import pathlib

import numpy as np
import pytest

mda = pytest.importorskip("MDAnalysis")

_TOPO = pathlib.Path(__file__).resolve().parents[1] / "pycusaxs" / "topology.py"


def _topology_module():
    spec = importlib.util.spec_from_file_location("pycusaxs_topology", _TOPO)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _universe(names, resnames, elements, masses):
    n = len(names)
    u = mda.Universe.empty(n, n_residues=n, atom_resindex=np.arange(n), trajectory=True)
    u.add_TopologyAttr("names", names)
    u.add_TopologyAttr("resnames", resnames)
    u.add_TopologyAttr("elements", elements)
    u.add_TopologyAttr("masses", masses)
    return u


# ---- M2: unknown key must raise, naming the key (needs the compiled module, host code only)

def test_unknown_key_raises_with_name():
    cuda = pytest.importorskip("pycusaxs_cuda")
    with pytest.raises(ValueError, match="'PO4'"):
        cuda._form_factor_coefficients("PO4")
    with pytest.raises(ValueError, match="''"):
        cuda._form_factor_coefficients("")


def test_known_key_has_nine_coefficients():
    cuda = pytest.importorskip("pycusaxs_cuda")
    c = cuda._form_factor_coefficients("C")
    assert len(c) == 9
    assert abs(sum(c[:4]) + c[8] - 6.0) < 0.01  # f(0) = Z


# ---- M3: a Martini water bead must never get tungsten's form factor

def test_atomistic_topology_passes():
    topo = _topology_module()
    u = _universe(["C1", "H1", "OW"], ["DOPC", "DOPC", "SOL"], ["C", "H", "O"], [12.011, 1.008, 15.999])
    topo.check_atomistic_elements(u.atoms)


def test_cg_beads_without_element_rejected():
    # MDAnalysis gives element '' for Martini beads read from a TPR
    topo = _topology_module()
    u = _universe(["NC3", "PO4", "W"], ["DOPC", "DOPC", "W"], ["", "", ""], [72.0, 72.0, 72.0])
    with pytest.raises(ValueError, match="no chemical element"):
        topo.check_atomistic_elements(u.atoms)


@pytest.mark.parametrize("name,resname,mass", [("W", "W", 72.0), ("W", "W", 183.84),
                                               ("X", "PW", 72.0), ("W1", "XXX", 72.0)])
def test_martini_water_named_W_rejected(name, resname, mass):
    topo = _topology_module()
    u = _universe(["C1", name], ["DOPC", resname], ["C", "W"], [12.011, mass])
    with pytest.raises(ValueError, match="Martini water"):
        topo.check_atomistic_elements(u.atoms)


def test_real_tungsten_accepted():
    topo = _topology_module()
    u = _universe(["W1"], ["WO4"], ["W"], [183.84])
    topo.check_atomistic_elements(u.atoms)
