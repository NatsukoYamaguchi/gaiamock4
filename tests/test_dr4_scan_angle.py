"""Scan-model numerical contracts and failure handling."""
import numpy as np
import pytest
from gaiamock.dr4_scan_angle import profile, evaluate


def test_profile_bic_and_error_scale():
    t=np.linspace(-1,1,40)
    X=np.column_stack([np.ones(40),t])
    y=2+3*t+np.sin(8*t)
    e=np.full(40,.2)
    a=profile(X,y,e,3)
    b=profile(X,y,2*e,3)
    assert b['formal_chi2']==pytest.approx(a['formal_chi2']/4)
    assert a['bic']==pytest.approx(a['formal_chi2']+np.log(2*np.pi*e**2).sum()+5*np.log(40))


def test_rank_deficiency():
    with pytest.raises(ValueError,match='Rank-deficient'):
        profile(np.ones((20,2)),np.zeros(20),np.ones(20))


def test_short_and_nonfinite_inputs():
    a=np.zeros(13)
    r=evaluate(a,a,a,a,np.ones(13),np.zeros(12),None,None,0.)
    assert r['scan_angle_status']=='insufficient_epochs'
    assert not r['scan_angle_tested']
    a[0]=np.nan
    r=evaluate(a,a,a,a,np.ones(13),np.zeros(12),None,None,0.)
    assert r['scan_angle_status']=='failed'
    assert not r['scan_angle_pass']
