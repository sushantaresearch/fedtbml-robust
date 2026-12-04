import logging
logging.getLogger("absl").setLevel(logging.ERROR)
import numpy as np
from dp_accounting import dp_event, rdp
from dp_accounting.pld import pld_privacy_accountant as pldacc
q=256/2100; T=8*3*9; delta=1e-5
paper=[1+x/10.0 for x in range(1,100)]+list(range(12,64))
fine=list(np.round(np.arange(1.01,3.0,0.01),4))+list(np.arange(3,64,0.25))+[64,96,128,256,512]
print("q",q,"T",T)
for s in (0.5,1.0,2.0,4.0):
    ev=dp_event.PoissonSampledDpEvent(q,dp_event.GaussianDpEvent(s))
    out=[]
    for name,o in (("paper_grid",paper),("fine_grid",fine)):
        a=rdp.RdpAccountant(o); a.compose(ev,T); eps,opt=a.get_epsilon_and_optimal_order(delta) if hasattr(a,"get_epsilon_and_optimal_order") else (a.get_epsilon(delta),None)
        out.append((name,round(eps,3),opt))
    p=pldacc.PLDAccountant(); p.compose(ev,T); out.append(("PLD",round(p.get_epsilon(delta),3)))
    print("sigma",s,out)
