"""Metric oracles for controlled-controller comparisons, without running a sweep."""
import numpy as np
from compare_controllers import Metrics,pool,estimate_lag


def main():
    a,b=Metrics([60,20]),Metrics([60,20])
    for value in [3.,4.]:
        a.add(np.array([value,value]),np.zeros(2),np.ones(2),np.array([.1,.25]),np.array([.2,.5]),0)
    b.add(np.array([12.,12.]),np.zeros(2),np.ones(2),np.array([.2,.5]),np.array([.2,.5]),1)
    combined=pool([{'steady':a.finish()},{'steady':b.finish()}],'steady')
    np.testing.assert_allclose(combined['rms_error_deg'],[np.sqrt((9+16+144)/3)]*2)
    assert combined['physics_steps']==3 and combined['contact_steps']==1
    np.testing.assert_allclose(combined['near_limit_fraction'],1/3)
    np.testing.assert_allclose(combined['max_error_deg'],[12,12])
    np.testing.assert_allclose(combined['mean_normalized_effort'],.5)
    x=np.sin(np.linspace(0,12*np.pi,600));y=np.r_[np.zeros(3),x[:-3]]
    for lag in estimate_lag(np.column_stack([x,x,y,y]),4.,.045):
        np.testing.assert_allclose(lag['lag_ms'],135.)
    print('PASS: weighted RMS pooling, effort/limit/contact metrics and lag sign')


if __name__=='__main__':main()
