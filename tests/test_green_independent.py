import copy
import numpy as np
import pytest
from scipy.io import savemat

from kd.dataset._green import GreenOperatorDataset, IndependentGreenOperatorDataset
from scripts.generate_green_independent import GaussianForcings, chebyshev, collocation
from kd.dataset._green import load_green
import json


def dataset():
    x, xi = np.linspace(0, 1, 5), np.linspace(0, 1, 7)
    base = GreenOperatorDataset("green_laplace", x, xi, np.arange(700.).reshape(7,100), np.arange(500.).reshape(5,100), np.zeros(5))
    return IndependentGreenOperatorDataset(base, np.full((7,100), -12345.), np.full((5,100), -54321.), dict(npz_sha256="a"*64))


@pytest.mark.parametrize("seed", range(5))
def test_external_batch_never_in_training_or_validation(seed):
    d = dataset();s = d.split(seed);old = d.original.split(seed)
    assert s["train"] == old["train"] and s["validation"] == old["validation"]
    assert s["exposed_diagnostic_test"] == old["test"]
    assert s["test"] == list(range(100,200))
    view = d.training_view(s)
    assert not np.any(view["response"] == -54321)
    assert not np.any(view["validation_response"] == -54321)
    d.U[:,100:] = 1e90;d.F[:,100:] = 1e90
    after = d.training_view(s)
    for k in view:np.testing.assert_array_equal(view[k], after[k])


@pytest.mark.parametrize("field", ["train", "validation"])
def test_reject_leaked_test_column(field):
    d = dataset();s = d.split();s[field][0] = 100
    with pytest.raises(ValueError, match="never enter"):d.training_view(s)


def test_chebyshev_differentiates_polynomial_and_constant_bvp():
    x,D,_ = chebyshev(32)
    np.testing.assert_allclose(D@x, 1, atol=1e-12)
    np.testing.assert_allclose(D@(x*x), 2*x, atol=1e-12)
    class Ones:
        def __call__(self,x):return np.ones((len(x),100))
    points=np.linspace(0,1,100);u,bc=collocation("laplace", Ones(), points, 32)
    np.testing.assert_allclose(u[:,:100], np.tile((points*(1-points)/2)[:,None],(1,100)), atol=1e-12)
    assert bc < 1e-12


def test_gp_seed_reproducibility_periodicity_and_new_draws():
    a = GaussianForcings(9941, periodic=True)
    b = GaussianForcings(9941, periodic=True)
    c = GaussianForcings(9942, periodic=True)
    grid=np.linspace(0,1,31)
    np.testing.assert_array_equal(a(grid), b(grid))
    assert not np.allclose(a(grid), c(grid))
    np.testing.assert_allclose(a([0])[0], a([1])[0], atol=1e-10)
    assert a.covariance_error < 1e-10


@pytest.mark.parametrize("manifest_family,valid", [("laplace",True),("advection",False)])
def test_loader_requires_optin_and_family_manifest(tmp_path,manifest_family,valid):
    d=dataset();p=tmp_path/'data/green/laplace.mat';p.parent.mkdir(parents=True)
    manifest=dict(version="green-independent-python-collocation-v1", family=manifest_family, role="independent_test_only_no_selection", npz_sha256="a"*64)
    savemat(p,dict(X=d.x[:,None],Y=d.xi[:,None],F=d.original.F,U=d.original.U,U_hom=d.u_hom[:,None],IndependentF=d.F[:,100:],IndependentU=d.U[:,100:],IndependentManifestJSON=json.dumps(manifest)))
    old=load_green("green_laplace",root=tmp_path)
    assert old.F.shape[1]==100 and old.split()["protocol"]=="whole_forcing_60_20_20"
    if valid:
        new=load_green("green_laplace",root=tmp_path,independent_test=True)
        assert len(new.split()["test"])==100 and new.F.shape[1]==200
    else:
        with pytest.raises(ValueError,match="manifest"):load_green("green_laplace",root=tmp_path,independent_test=True)
