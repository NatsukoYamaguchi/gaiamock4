import numpy as np
import pytest
from gaiamock.dr4_pipeline import run_dr4_pipeline


def arrays(n=20):
    rng=np.random.default_rng(10)
    return [np.arange(n)*5/365.25,rng.uniform(0,6,n),rng.normal(size=n),np.zeros(n),np.ones(n)]


def test_gates_do_not_fit(monkeypatch):
    def forbidden(**kw): raise AssertionError('Fitter called for rejected source')
    monkeypatch.setattr('gaiamock.dr4_pipeline.gm.fit_full_astrometric_cascade',forbidden)
    assert run_dr4_pipeline(arrays(0),1)['status']=='no_accepted_epochs'
    assert run_dr4_pipeline(arrays(12),1)['status']=='insufficient_coverage'
    assert run_dr4_pipeline(arrays(13),1)['status']=='triage_rejected'
    a=arrays();a[0]=np.arange(20)/365.25
    assert not run_dr4_pipeline(a,1)['covered']


def test_scale_and_invalid_inputs():
    a=arrays();a[3]=np.random.default_rng(20).normal(size=20)*.1
    x=run_dr4_pipeline(a,1);y=run_dr4_pipeline(a,2)
    assert y['chi2_5']==pytest.approx(x['chi2_5']/4)
    a[0]=a[0][::-1]
    with pytest.raises(ValueError):run_dr4_pipeline(a,1)


@pytest.mark.parametrize('field,value,passes', [
    ('a0_mas',5.,False), ('a0_mas',5.001,True),
    ('parallax_fitted_mas',5.,False), ('parallax_fitted_mas',-6.,False),
    ('reduced_chi2_orbit',1.5,False), ('reduced_chi2_orbit',1.499,True),
    ('sigma_a0_mas',0.,False), ('sigma_parallax_mas',np.nan,False),
    ('uncertainty_valid',False,False), ('search_boundary',True,False),
])
def test_first_pass_boundaries(field,value,passes):
    from gaiamock.dr4_pipeline import first_pass_checks
    orbit=dict(a0_mas=6.,sigma_a0_mas=1.,parallax_fitted_mas=6.,
               sigma_parallax_mas=1.,reduced_chi2_orbit=1.,
               uncertainty_valid=True,search_boundary=False)
    orbit[field]=value
    assert all(first_pass_checks(orbit).values()) == passes
