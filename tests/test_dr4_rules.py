import numpy as np
import pytest
from gaiamock.dr4_rules import passes, distinct
from gaiamock.dr4_runner_up import gap_of, runner_up

@pytest.mark.parametrize('rule,d,gap,expected',[('A',10,80,True),('A',10,79.99,False),('B',29.99,100,False),('B',30,60,True),('A',100,4.99,False),('A',100,5,True)])
def test_short_rules(rule,d,gap,expected):
    assert bool(passes(rule,220,d,0,gap,440,1))==expected

def test_long_and_distinct():
    assert passes('A',4000,-100,10,0,3000,1)
    assert not passes('A',4000,100,10,0,1000,1)
    assert passes('B',4000,0,30,5,1000,1)
    assert distinct(100,103,1)
    assert not distinct(4000,2000,1)

def test_gap_new_better_minimum_and_no_alternative():
    assert gap_of(100,20,200,10,300,30)==(-10,200)
    gap,period=gap_of(100,20,100,20,np.nan,np.inf)
    assert np.isposinf(gap) and np.isnan(period)

def test_invalid_arrays_never_enter_c():
    with pytest.raises(ValueError):runner_up(*[np.ones(12)]*5,c_funcs=object())
