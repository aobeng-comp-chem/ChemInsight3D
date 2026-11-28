"""Analytic and conservation tests for independently implemented analyses."""
import copy
import math
import os
from dataclasses import replace
import numpy as np
import pytest
from analysis import quantitative as sa


def system():
    # Deliberately interleaved AO atom order; never group/sort the basis.
    basis = [dict(CENTER=a, orb_val="s", exps=[.4 + i], coeffs=[1.0],
                  xcenter=float(a), ycenter=0., zcenter=0.) for i, a in enumerate([2, 1, 2, 1])]
    rng = np.random.default_rng(20)
    x = rng.normal(size=(4, 4)); s = x @ x.T + np.eye(4)
    w, v = np.linalg.eigh(s)
    c = (v / np.sqrt(w)) @ v.T
    pa = (c * np.array([1., 1., .3, 0.])) @ c.T
    pb = (c * np.array([1., 0., .1, 0.])) @ c.T
    return sa.Wavefunction("synthetic", "alpha", basis, [(2, 0., 0., 0.), (2, 1., 0., 0.)],
                          s, pa, pb, (0, 0), c, np.array([-.8, -.3, .2, .4]),
                          np.array([1., 1., .3, 0.]), sa.basis_fingerprint(basis))


def cube(data, half=5., atoms=None):
    shape = data.shape
    return dict(data=data, dimensions=shape, origin=np.array([-half]*3),
                spacing=tuple(2*half/(n-1) for n in shape), unit_bohr=True,
                atoms=np.array([1, 1] if atoms is None else atoms),
                coordinates=np.array([[0., 0., 0.], [1., 1., 1.]]), bonds=[])


def mesh(n=51, half=5.):
    return np.meshgrid(*[np.linspace(-half, half, n)]*3, indexing="ij")


def test_fragment_validation_and_remainder():
    assert sa.parse_fragments("Metal: 1\nLigand: 3-4", 5) == {"Metal":[0], "Ligand":[2,3], "Other atoms":[1,4]}
    for bad in ("X: 1\nY: 1", "X: 0", "X: 6", "X: 4-2", "X: 1\nX: 2", "X"):
        with pytest.raises(ValueError):
            sa.parse_fragments(bad, 5)


@pytest.mark.parametrize("method", ["Mulliken", "Lowdin"])
def test_populations_conserve_electrons_and_preserve_ao_order(method):
    wave = system(); basis = copy.deepcopy(wave.basis)
    c, s, pa, pb = (a.copy() for a in (wave.coefficients, wave.overlap, wave.alpha_density, wave.beta_density))
    weights = sa.orbital_atom_weights(wave, method)
    np.testing.assert_allclose(weights.sum(axis=0), 1, atol=1e-12)
    fragments = sa.parse_fragments("A: 1\nB: 2", 2)
    result = sa.fragment_analysis(wave, fragments, method)
    np.testing.assert_allclose(result["weights"].sum(axis=0), 1, atol=1e-12)
    assert np.trapezoid(result["dos"].sum(axis=0), result["dos_energy"]) == pytest.approx(4, abs=1e-5)
    charges = sa.atomic_charge_spin(wave, method, fragments)
    assert charges["electrons"].sum() == pytest.approx(3.4)
    assert charges["spin"].sum() == pytest.approx(1.2)
    assert charges["charge"].sum() == pytest.approx(.6)
    assert wave.basis == basis
    for actual, before in zip((wave.coefficients, wave.overlap, wave.alpha_density, wave.beta_density), (c, s, pa, pb)):
        np.testing.assert_array_equal(actual, before)
    assert sa.basis_fingerprint(wave.basis[::-1]) != wave.basis_id


def test_signed_mulliken_and_ecp_charges():
    w = system(); s = np.array([[1., .8], [.8, 1.]])
    c = np.array([[1.], [-.2]]) / np.sqrt(.72)
    p = c @ c.T
    w = replace(w, basis=w.basis[:2], coefficients=c, overlap=s,
                alpha_density=p, beta_density=np.zeros((2,2)), core=(0, 1))
    weights = sa.orbital_atom_weights(w, "Mulliken")
    assert weights[0,0] < 0
    assert weights.sum() == pytest.approx(1)
    r = sa.atomic_charge_spin(w, "Mulliken")
    assert r["charge"].sum() == pytest.approx(2)  # effective nuclei 3, one electron


def test_matching_sign_permutation_and_degenerate_rotation():
    w = system(); c = w.coefficients; before = c.copy()
    permutation = [2,0,3,1]; signs = np.array([-1,1,-1,1])
    b = c[:,permutation] * signs
    r = sa.orbital_matching(c, b, w.overlap)
    assert {i:j for i,j,_,_ in r["matches"]} == {i:permutation.index(i) for i in range(4)}
    for i,j,score,phase in r["matches"]:
        assert score == pytest.approx(1)
        assert phase == signs[j]
    angle = .63; rotation = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    b = c.copy(); b[:,:2] = c[:,:2] @ rotation
    r = sa.orbital_matching(c, b, w.overlap, np.array([-.5,-.5,.2,.4]))
    np.testing.assert_allclose(r["groups"][0]["singular_values"], 1, atol=1e-12)
    np.testing.assert_array_equal(c, before)
    with pytest.raises(ValueError, match="ordered"):
        sa.compare_wavefunctions(w, replace(w,basis_id="different"))


def test_constant_volume_and_angstrom_integration():
    c = cube(np.full((11,13,15), 2.))
    assert sa.volume_integral(c["data"], c) == pytest.approx(2000)
    ang = dict(c, origin=c["origin"]*sa.BOHR_TO_ANGSTROM,
               spacing=np.array(c["spacing"])*sa.BOHR_TO_ANGSTROM,unit_bohr=False)
    assert sa.volume_integral(ang["data"],ang) == pytest.approx(2000)
    negative = dict(c, spacing=(-c["spacing"][0],*c["spacing"][1:]))
    assert sa.volume_integral(negative["data"],negative) == pytest.approx(2000)


def test_difference_integrals_centres_and_conservative_projection():
    x,y,z = mesh(81, 6.)
    a = cube(np.exp(-((x-1)**2+y*y+z*z))/np.pi**1.5, half=6.)
    b = cube(np.exp(-((x+1)**2+y*y+z*z))/np.pi**1.5, half=6.)
    r = sa.density_difference(a,b,direction=(1,1,0))
    assert r["net"] == pytest.approx(0,abs=1e-12)
    assert r["gain"] == pytest.approx(math.erf(1),abs=.003)
    assert r["loss"] == pytest.approx(r["gain"])
    assert r["gain_centre"][0] > 1
    assert r["loss_centre"][0] < -1
    assert r["cumulative"][-1] == pytest.approx(r["net"],abs=1e-10)
    shifted = dict(b,origin=b["origin"]+1)
    with pytest.raises(ValueError):
        sa.density_difference(a,shifted)
    # Constant nonzero profile also preserves endpoint bin mass.
    positions, profile = sa.projected_density_profile(np.ones_like(x), a, (0,0,1),120)
    assert profile.sum()*(positions[1]-positions[0]) == pytest.approx(12**3)


def test_grid_normalization_and_boundary_diagnostics():
    x,y,z = mesh(81,8.)
    psi = np.exp(-np.sqrt(x*x+y*y+z*z))/np.sqrt(np.pi)
    c = cube(psi,half=8.)
    report = sa.grid_diagnostics(c,"orbital",1)
    assert report["integral"] == pytest.approx(1,abs=.002)
    assert report["boundary_fraction"] < 1e-5
    assert sa.grid_diagnostics(cube(np.ones((5,5,5))),"density")["boundary_fraction"] > .5


def test_arbitrary_bond_line_is_not_snapped_to_cartesian_axis():
    x,y,z = mesh(21)
    c = cube(x+2*y+3*z)
    r = sa.bond_profile(c,0,1,samples=31)
    np.testing.assert_allclose(r["values"], np.linspace(0,6,31),atol=1e-12)
    assert r["length"] == pytest.approx(np.sqrt(3))
    with pytest.raises(ValueError):
        sa.bond_profile(c,0,0)


@pytest.mark.parametrize("kind,value", [("density",2.),("orbital",4.)])
def test_spherical_average_constant_field_and_coverage(kind,value):
    c = cube(np.full((21,21,21),2.))
    r = sa.spherical_profile(c,0,radius_angstrom=sa.BOHR_TO_ANGSTROM,kind=kind)
    np.testing.assert_allclose(r["average"],value,atol=1e-12)
    assert r["cumulative"][-1] == pytest.approx(value*4*np.pi/3,rel=.0001)
    np.testing.assert_array_equal(r["coverage"],1)
    r = sa.spherical_profile(c,0,radius_angstrom=6*sa.BOHR_TO_ANGSTROM,kind=kind)
    assert r["coverage"][-1] < 1


def test_rigid_grid_comparison_preserves_atom_indices_and_phase():
    x,y,z = mesh(41)
    a = cube(x*np.exp(-(x*x+y*y+z*z)/2))
    a["atoms"] = np.array([1,6,8])
    a["coordinates"] = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    rotation=np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
    t=np.array([.2,-.3,.7])
    b=dict(a,data=-y*np.exp(-(x*x+y*y+z*z)/2),origin=a["origin"]+t,
           coordinates=a["coordinates"]@rotation+t)
    before = a["coordinates"].copy()
    result = sa.compare_orbital_cubes(a,b,align=True)
    assert result["rmsd_bohr"] == pytest.approx(0,abs=1e-12)
    assert result["score"] == pytest.approx(1,abs=1e-8)
    assert result["phase"] == -1
    assert result["a_coverage"] > .999
    np.testing.assert_array_equal(a["coordinates"],before)


def test_nci_full_selection_is_not_limited_to_scatter_sample():
    x,y,z=mesh(17,3.)
    c=cube(.02*np.exp(-(x*x+y*y+z*z)/5),half=3.)
    r=sa.nci_scatter(c,s_max=100,max_points=10)
    selected=sa.nci_selection(r,(-1,1,0,100))
    assert len(r["displayed"]) <= 10
    assert len(selected) == len(r["indices"]) > 10
    assert np.all(r["signed"].ravel()[selected] <= 0)
    with pytest.raises(ValueError):
        sa.nci_scatter(dict(c,data=-c["data"]))


ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES=[os.path.join(ROOT,"test_files","closed-shell","gaussian","feco5-hf.fchk"),
         os.path.join(ROOT,"test_files","closed-shell","cfour","MOLDEN_new.molden"),
         os.path.join(ROOT,"test_files","closed-shell","cfour","MOLDEN.47")]


@pytest.mark.parametrize("path",SOURCES)
def test_real_source_basis_order_and_charge_conservation(path):
    if not os.path.isfile(path):
        pytest.skip("Source fixture unavailable")
    from localization_io import get_localization_inputs
    key=os.path.splitext(path)[0]+".40" if path.endswith(".47") else None
    c,s,basis=get_localization_inputs(path,key_path=key)
    before=copy.deepcopy(basis); coefficients=c.copy()
    wave=sa.load_wavefunction(path)
    assert wave.basis_id == sa.basis_fingerprint(before)
    np.testing.assert_array_equal(wave.coefficients,coefficients)
    for method in sa.POPULATION_METHODS:
        r=sa.atomic_charge_spin(wave,method)
        assert r["electrons"].sum() == pytest.approx(r["total_electrons"],abs=1e-7)
        assert r["spin"].sum() == pytest.approx(r["total_spin"],abs=1e-7)
    assert basis == before
    np.testing.assert_array_equal(c,coefficients)



def test_loaded_group_keeps_exact_ao_rows_and_rejects_reordered_metadata():
    path=SOURCES[0]
    if not os.path.isfile(path):
        pytest.skip("Source fixture unavailable")
    from source_details import _serialise_basis_functions
    wave=sa.load_wavefunction(path)
    basis_before=copy.deepcopy(wave.basis)
    # A temporary rotation of orbital columns is allowed; AO rows stay fixed.
    c=wave.coefficients[:,:2] @ np.array([[.6,-.8],[.8,.6]])
    details=dict(basis_functions=_serialise_basis_functions(wave.basis,wave.atom_info),
                 orbitals=[dict(index=i+1,coefficients=c[:,i].tolist(),energy=-.5,occupation=2.) for i in range(2)])
    actual,_,_,_=sa.orbitals_from_details(wave,details)
    np.testing.assert_array_equal(actual,c)
    assert wave.basis==basis_before
    details["basis_functions"]=details["basis_functions"][::-1]
    with pytest.raises(ValueError,match="ordered"):
        sa.orbitals_from_details(wave,details)


def test_open_shell_source_preserves_spin_and_basis_order():
    path=os.path.join(ROOT,"test_files","open","water-b3lpy-def2tzvp-nbo.47")
    if not os.path.isfile(path):
        pytest.skip("Open-shell fixture unavailable")
    a=sa.load_wavefunction(path,"alpha");b=sa.load_wavefunction(path,"beta")
    assert a.basis_id==b.basis_id
    assert not np.array_equal(a.coefficients,b.coefficients)
    for method in sa.POPULATION_METHODS:
        r=sa.atomic_charge_spin(a,method)
        assert r["electrons"].sum()==pytest.approx(10,abs=1e-7)
        assert r["spin"].sum()==pytest.approx(2,abs=1e-7)
