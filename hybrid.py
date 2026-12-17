"""Finite-horizon stochastic hybrid CBF, adapted from Marley (2024), Sec. 5.3.
Run: python hybrid.py. NumPy and Matplotlib only. No classes or QP package.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from pathlib import Path
import csv

# Same physical model and nominal feedback as the single-integrator example.
x_0 = np.array([-2., 0.])
x_d = np.array([3., 0.])
P = np.array([0., 0.])
R = 1.
K_p = .8
T = 8.
dt = .005
N = 10000
N_test = 5000
N_plot = 300
seed = 20261130
sigma_design = .6
k = .02
p_T = 1-np.exp(-1.5)
delta = .07
# Two half-planes, restricting avoidance to the upper side.
angles = np.pi/4+np.arange(2)*np.pi/2
tau = np.column_stack((np.cos(angles),np.sin(angles)))
q_0 = 1 # upper-left normal; strictly safe initial mode
names = ['nominal','circular','memoryless','hybrid']
labels = ['Nominal','Circular CBF','Two CBFs: no hysteresis','Two CBFs: hysteresis']
folder = Path(__file__).resolve().parent/'hybrid_results'


def h(x):
    return R**2-np.sum((x-P)**2,axis=-1)


def B(x):
    # Columns are the individual half-plane barrier values.
    return R-(x-P)@tau.T


# Equal theoretical bound at T, not equal numerical lambda.
epsilon_0 = p_T*np.exp(k*T)
lambda_c = np.log1p(-epsilon_0)/h(x_0)
lambda_h = np.log1p(-epsilon_0)/B(x_0)[q_0]


def u_nom(x):
    return -K_p*(x-x_d)


def project(u_n,a,b):
    # Same closed-form QP solution as in the single-integrator chapter.
    norm2 = np.sum(a*a,axis=1)
    violation = np.maximum(0,np.sum(a*u_n,axis=1)-b)
    if np.any((norm2 == 0) & (violation > 0)):
        raise ValueError("Infeasible constraint at zero normal")
    correction = np.divide(violation,norm2,out=np.zeros_like(b),where=norm2>0)
    return u_n-correction[:,None]*a


def u(x,q,controller):
    u_n = u_nom(x)
    if controller == 'nominal':
        return u_n,q
    if controller == 'circular':
        d2 = np.sum((x-P)**2,axis=1)
        a = -2*(x-P)
        b = 2*sigma_design**2*(1-lambda_c*d2) + k/lambda_c*np.expm1(np.minimum(-lambda_c*h(x),700.))
        # Avoid exponential overflow on far-away states: the finite constraint
        # is then inactive. Clipping only far beyond any simulated value.
        return project(u_n,a,b),q
    # The only difference between these two controllers is hysteresis.
    # In continuous time the left-to-right threshold is x1 = delta/sqrt(2);
    # the reverse threshold is x1 = -delta/sqrt(2), for P=(0,0).
    b_all = B(x)
    i = np.arange(len(x))
    q_best = np.argmin(b_all,axis=1)
    gap = b_all[i,q]-b_all[i,q_best]
    q = q.copy()
    change = gap >= delta if controller == 'hybrid' else gap > 0
    q[change] = q_best[change]
    b_active = b_all[i,q]
    a = -tau[q]
    b = -lambda_h*sigma_design**2/2 + k/lambda_h*np.expm1(np.minimum(-lambda_h*b_active,700.))
    return project(u_n,a,b),q


def synergy_gap():
    # Fixed-mode undesired equilibria of the finite-horizon drift.
    m = np.log1p(lambda_h**2*sigma_design**2/(2*k))/lambda_h
    shift = R+m-(x_d-P)@tau.T
    critical = x_d+shift[:,None]*tau
    barriers = B(critical)
    gaps = np.diag(barriers)-np.min(barriers,axis=1)
    return min(gaps[shift > 0])


def simulate(controller,sigma,n,save_paths=False,step=dt):
    dt = step
    steps = int(round(T/dt))
    rng = np.random.default_rng(seed) # same increments across controllers
    x = np.tile(x_0,(n,1))
    q = np.full(n,q_0,dtype=int)
    halfplanes = controller in ('memoryless','hybrid')
    physical = np.ones(n,dtype=bool)
    active = physical.copy()
    jumps = np.zeros(n,dtype=int)
    effort = np.zeros(n)
    intervention = np.zeros(n)
    p_phys = np.ones(steps+1)
    p_act = np.ones(steps+1)
    keep = min(n,N_plot) if save_paths else 0
    paths = np.empty((steps+1,keep,2)); paths[0] = x[:keep]
    for j in range(steps):
        u_j = u_nom(x)
        # Identical convention for all: nominal continuation after a detected
        # physical collision. An active half-plane exit is recorded, but the
        # safeguarding law continues until physical collision.
        mask = physical if controller != 'nominal' else np.zeros(n,dtype=bool)
        q_old = q[mask].copy()
        u_j[mask],q[mask] = u(x[mask],q[mask],controller)
        jumps[mask] += q[mask] != q_old
        effort += dt*np.sum(u_j*u_j,axis=1)
        intervention += dt*np.sum((u_j-u_nom(x))**2,axis=1)
        x += dt*u_j + sigma*np.sqrt(dt)*rng.standard_normal((n,2))
        paths[j+1] = x[:keep]
        physical &= h(x)<0
        # Test the old active barrier BEFORE any switch at the next step.
        if halfplanes:
            active &= (B(x)[np.arange(n),q]<0) & physical
        else:
            active &= physical
        p_phys[j+1] = physical.mean()
        p_act[j+1] = active.mean()
    error = np.linalg.norm(x-x_d,axis=1)
    # Retain individual survival indicators for paired comparisons.
    result = dict(controller=controller,sigma=sigma,N=n,
                  physical=physical.mean(),active=active.mean(),
                  terminal_error=error.mean(),effort=effort.mean(),
                  intervention=intervention.mean(),
                  switches=jumps.mean(),safe_target=(physical & (error<=1)).mean())
    return result,paths,p_phys,p_act,physical,jumps


def write_csv(filename,rows):
    with open(folder/filename,'w',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def comparison():
    results = []
    fig,ax = plt.subplots(1,4,figsize=(13,3.7),constrained_layout=True)
    fig_p,ap = plt.subplots(1,2,figsize=(10,3.7),constrained_layout=True)
    t = np.arange(round(T/dt)+1)*dt
    theta = np.linspace(0,2*np.pi,200)
    curves = {'time':t,'bound':epsilon_0*np.exp(-k*t)}
    for i,controller in enumerate(names):
        print('Main:',controller,flush=True)
        row,Y,p_phys,p_act,physical,jumps = simulate(controller,sigma_design,N,True)
        results.append(row)
        if controller=='memoryless':
            survival_no = physical.copy(); switches_no = jumps.copy()
        if controller=='hybrid':
            diff = physical.astype(float)-survival_no.astype(float)
            sd = diff.std(ddof=1)/np.sqrt(N)
            switch_diff = jumps-switches_no
            write_csv('paired_comparison.csv',[dict(N=N,hybrid_minus_memoryless_safety=diff.mean(),
                        CI_low=diff.mean()-1.96*sd,CI_high=diff.mean()+1.96*sd,
                        mean_switch_difference=switch_diff.mean(),
                        hybrid_only=int((diff>0).sum()),memoryless_only=int((diff<0).sum()))])
        ax[i].add_collection(LineCollection(Y[::5].swapaxes(0,1),alpha=.07,linewidths=.6,colors='C0'))
        ax[i].fill(P[0]+R*np.cos(theta),P[1]+R*np.sin(theta),color='C3',alpha=.35)
        if controller in ('memoryless','hybrid'):
            xx = np.linspace(-5,5,300)
            ax[i].plot(xx,P[1]+np.sqrt(2)*R-np.abs(xx-P[0]),'k--',lw=1)
        ax[i].plot(*x_0,'ko'); ax[i].plot(*x_d,'k*',ms=9)
        ax[i].set(title=labels[i],xlabel='$x_1$ [m]',xlim=(-5,5),ylim=(-4,4),aspect='equal')
        ax[i].grid(alpha=.15)
        ax[i].text(.03,.97,f'Safety: {row["physical"]:.1%}',transform=ax[i].transAxes,va='top',fontsize=9)
        ap[0].plot(t,p_phys,label=labels[i]);
        if controller!='nominal': ap[1].plot(t,p_act,label=labels[i])
        curves[controller+'_physical']=p_phys; curves[controller+'_active']=p_act
    ax[0].set_ylabel('$x_2$ [m]')
    for a,title in zip(ap,['Physical trajectory safety','Active-barrier trajectory safety']):
        a.plot(t,curves['bound'],'k--',label='Design bound (circular/hybrid)')
        a.set(title=title,xlabel='Time [s]',ylabel='Probability',ylim=(0,1.03)); a.grid(alpha=.2)
    ap[0].legend(fontsize=8,loc='lower left'); ap[1].legend(fontsize=8,loc='lower left')
    fig.savefig(folder/'trajectories.png',dpi=180); fig_p.savefig(folder/'probabilities.png',dpi=180)
    plt.close(fig); plt.close(fig_p)
    write_csv('summary.csv',results)
    np.savetxt(folder/'probabilities.csv',np.column_stack(list(curves.values())),delimiter=',',header=','.join(curves),comments='')
    return results


def stress_test(main):
    rows = []
    for sigma in [.3,.6,.9]:
        for controller in names[1:]:
            if sigma==sigma_design:
                rows.append(next(row for row in main if row['controller']==controller))
            else:
                print('Stress:',sigma,controller,flush=True)
                rows.append(simulate(controller,sigma,N_test)[0])
    write_csv('noise_stress.csv',rows)
    fig,ax = plt.subplots(1,3,figsize=(10.5,3.5),constrained_layout=True)
    for controller in names[1:]:
        data = [r for r in rows if r['controller']==controller]
        for a,key in zip(ax,['physical','terminal_error','switches']):
            a.plot([r['sigma'] for r in data],[r[key] for r in data],'-o',label=labels[names.index(controller)])
    for a,y in zip(ax,['Sampled trajectory safety','Terminal error [m]','Mean mode changes']):
        a.set(xlabel='Actual diffusion $\\sigma$',ylabel=y); a.grid(alpha=.2)
    ax[0].legend(fontsize=7); ax[0].set_ylim(0,1.03)
    fig.savefig(folder/'noise_stress.png',dpi=180); plt.close(fig)


if __name__=='__main__':
    folder.mkdir(exist_ok=True)
    print('lambda_c =',lambda_c,'lambda_h =',lambda_h,'synergy gap =',synergy_gap(),flush=True)
    assert 0<delta<synergy_gap()
    main = comparison()
    stress_test(main)
