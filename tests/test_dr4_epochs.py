import numpy as np
import pytest
from astropy.table import Table
from gaiamock.dr4_epochs import (DR4Retention, retain_dr4_transits, sample_dr4_epochs,
                                visibility_periods, JD_COLUMN, ANGLE_COLUMN, PARALLAX_COLUMN)


def calibration(tmp_path, p=.8):
    path = tmp_path/'acceptance.csv'
    path.write_text('G_lo,n_sources,ratio_accepted_over_gost_mean,density_class\n'
                    f'10,1e2,{p},<3e3\n12,100,{p},<3e3\n11,1,0,<3e3\n')
    return DR4Retention(path)


def table(jd):
    return Table({JD_COLUMN:jd, ANGLE_COLUMN:np.arange(len(jd))*.1,
                  PARALLAX_COLUMN:np.arange(len(jd))*-.2})


def test_window_reference_and_alignment(tmp_path):
    tab = table([2458868.5,2457936.875,2456891.5,2457000.])
    out = retain_dr4_transits(tab,11,'<3e3',calibration(tmp_path,1.),np.random.default_rng(7))
    np.testing.assert_array_equal(out.predicted_indices,[3,1])
    np.testing.assert_allclose(out.t_ast_yr,[(2457000.-2457936.875)/365.25,0])
    np.testing.assert_array_equal(out.psi,tab[ANGLE_COLUMN][[3,1]])
    np.testing.assert_array_equal(out.plx_factor,tab[PARALLAX_COLUMN][[3,1]])
    assert out.metadata['n_predicted'] == 2


def test_reproducibility_and_no_extra_thinning(tmp_path):
    tab = table(2457000.+np.arange(1000))
    model = calibration(tmp_path)
    a = retain_dr4_transits(tab,11,'<3e3',model,np.random.default_rng(31))
    b = retain_dr4_transits(tab,11,'<3e3',model,np.random.default_rng(31))
    np.testing.assert_array_equal(a.predicted_indices,b.predicted_indices)
    assert 760 < len(a.jd) < 840  # would fail for double retention near 0.72
    full = retain_dr4_transits(tab,11,'<3e3',calibration(tmp_path,1.),np.random.default_rng(31))
    assert len(full.jd) == 1000


def test_coverage_and_empty(tmp_path):
    assert visibility_periods([]) == 0
    assert visibility_periods([8,0,4]) == 1  # strictly >4, sorted first
    assert visibility_periods([0,4.01,8.02]) == 3
    for n, covered in [(12,False),(13,True)]:
        out = retain_dr4_transits(table(2457000.+np.arange(n)*5),11,'<3e3',
                                  calibration(tmp_path,1.),np.random.default_rng(3))
        assert out.metadata['covered'] == covered
    out = retain_dr4_transits(table([2457000.]),11,'<3e3',calibration(tmp_path,0.),np.random.default_rng(3))
    assert len(out.jd) == out.metadata['vis_accepted'] == 0
    out = retain_dr4_transits(table(2457000.+np.arange(20)*.1),11,'<3e3',
                              calibration(tmp_path,1.),np.random.default_rng(3))
    assert out.metadata['n_accepted'] == 20 and not out.metadata['covered']


def test_calibration_support(tmp_path):
    model = calibration(tmp_path)
    assert model.probability(11,'<3e3') == .8  # sparse bin excluded
    for G, label in [(9,'<3e3'),(np.nan,'<3e3'),(11,'unknown')]:
        with pytest.raises(ValueError):
            model.probability(G,label)
    path = tmp_path/'varying.csv'
    path.write_text('G_lo,n_sources,ratio_accepted_over_gost_mean,density_class\n'
                    '10,100,.6,<3e3\n12,100,.8,<3e3\n11,1,0,<3e3\n')
    varying = DR4Retention(path)
    assert varying.probability(11.05,'<3e3') == pytest.approx(.7)


def test_public_api_uses_raw_dr4_scans(tmp_path,monkeypatch):
    def fake(ra, dec, release, binned):
        assert (ra,dec,release,binned) == (10.,20.,'dr4',True)
        return table(2457000.+np.arange(20)*5)
    monkeypatch.setattr('gaiamock.dr4_epochs.get_gost_one_position',fake)
    out = sample_dr4_epochs(10.,20.,11.,density_class='<3e3',retention=calibration(tmp_path,1.),rng=np.random.default_rng(0))
    assert out.metadata['n_accepted'] == 20
