"""Bounded nonlinear bicycle MPC with CasADi/IPOPT direct shooting.

The slower PyTorch/SciPy prototype below is retained for offline comparison.
The native entry uses CasADi/IPOPT on the same 30 control-request variables.
Three initializations mitigate local minima. Road/risk penalties guide optimization;
the unchanged native hard road/contact selector admits the resulting paths.
This is classical nonlinear MPC, not DR-CVaR/contingency MPC or a SOTA claim.
"""
import time

import numpy as np
import torch
from scipy.optimize import minimize

from .mppi_native import HORIZON,search as control_search

MAX_ITERATIONS = 12
MAX_EVALUATIONS = 24


def evaluate(problem,program,gradient=False):
    controls = torch.as_tensor(program,device=problem.device,dtype=torch.float32).reshape(HORIZON,2)
    controls = controls.detach().requires_grad_(gradient)
    state = problem.initial[None]
    states = []
    for step in range(HORIZON):
        state = problem.dynamics(state,controls[step:step+1])
        states.append(state)
    trajectory = torch.stack(states,dim=1)[None]
    cost = problem.terminal_cost(trajectory,controls[None,None]).sum()
    if gradient:
        cost.backward()
        return float(cost.detach().cpu()),controls.grad.detach().cpu().numpy().reshape(-1).astype(float)
    return float(cost.detach().cpu())


def solve_torch_prototype(problem,session):
    begin = time.perf_counter()
    current = float(problem.initial[5].cpu())
    warm = getattr(session,'_nmpc_warm',None)
    if warm is None:warm=np.tile([current,.5],(HORIZON,1))
    else:warm=np.vstack((warm[1:],warm[-1:]))
    starts = [warm.copy(),np.tile([np.clip(current-.12,-1.,1.),.5],(HORIZON,1)),
        np.tile([np.clip(current+.12,-1.,1.),.5],(HORIZON,1))]
    bounds = [b for _ in range(HORIZON) for b in [(-1.,1.),(-.375,.75)]]
    programs,receipts = [],[]
    with torch.enable_grad():
        for initial in starts:
            outcome = minimize(lambda u:evaluate(problem,u,True),initial.reshape(-1),
                method='L-BFGS-B',jac=True,bounds=bounds,
                options={'maxiter':MAX_ITERATIONS,'maxfun':MAX_EVALUATIONS,'maxls':8,'ftol':1e-5,'gtol':1e-4})
            if not np.isfinite(outcome.x).all() or not np.isfinite(outcome.fun):
                raise ValueError('Non-finite nonlinear MPC solution')
            programs.append(np.asarray(outcome.x).reshape(HORIZON,2))
            receipts.append(dict(cost=float(outcome.fun),converged=bool(outcome.success),
                status=str(outcome.message),iterations=int(outcome.nit),evaluations=int(outcome.nfev)))
    order=np.argsort([r['cost'] for r in receipts])
    session._nmpc_warm=programs[int(order[0])].copy()
    # Initial and optimized programs belong to this direct-shooting search;
    # none are trajectories borrowed from the old lateral grid.
    values=[programs[i] for i in order]+starts
    return problem.tensor(np.asarray(values)),dict(method='NONLINEAR_BICYCLE_MPC_V1',
        solver='scipy.optimize L-BFGS-B with PyTorch exact model gradients',path_prefix='nmpc_bicycle',
        control_steps=HORIZON,control_dimensions=2,initializations=len(starts),
        maximum_iterations=MAX_ITERATIONS,maximum_evaluations=MAX_EVALUATIONS,solves=receipts,
        solve_ms=1000.*(time.perf_counter()-begin),
        scope='bounded nonlinear direct-shooting MPC with shared tracker and hard final selector; no DR-CVaR or original-paper benchmark claim')


def search(session,reference,shifts,cap,visibility_actor=None,field=None):
    from .casadi_nmpc import solve
    for value in control_search(session,reference,shifts,cap,visibility_actor,field,solver=solve):yield value


solve_torch_prototype.device='cpu'


def configure(cls):
    from . import fast_round
    from .cem_frenet import offsets
    if fast_round.action_pool is not search:fast_round._reference_action_pool=fast_round.action_pool
    fast_round.action_pool=search
    cls.optimizer_offsets=offsets
    cls.proposal_method='CASADI_NONLINEAR_MPC_V2'
