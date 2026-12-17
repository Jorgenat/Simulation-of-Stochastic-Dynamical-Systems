import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import csv
import sys
from pathlib import Path

output_folder = Path("single_integrator_results")


# Original control barrier function (one row per realization)
def h(x):
    return R**2-np.sum((x-P)**2, axis=-1)


# Simulation parameters
x_0 = np.array([-2.0, 0.0])
x_d = np.array([3.0, 0.0])
P = np.array([0.0, 0.0])
R = 1
sigma = 0.6
K_p = 0.8
T = 8
delta_t = 0.005
N = 10000
N_plot = 1000
plot_stride = 8
trajectory_alpha = 0.045
l = 0.5
a = 2
q = l*h(x_0)/np.log(a/(a-h(x_0)))
k = 0.15
alpha = 0.3
k_r = 0.15
eps = 1-np.exp(l*h(x_0))
random_seed = 20261130
rng = np.random.default_rng(random_seed)
probability_levels = [0.50, 0.75, 0.90, 0.95, 0.99, 0.999, 0.9999]

safety_notions = ['nominal', 'deterministic', 'zeroing', 'expectation',
                  'finite', 'pointwise', 'exponential', 'rational', 'almost sure']
titles = ['Nominal controller',
          r'Deterministic: $\nabla h^Tu+kh\leq0$',
          r'Zeroing: $\mathcal{L}h+kh\leq0$',
          r'Expectation: $\mathcal{L}h\leq0$',
          r'Finite: $\mathcal{L}H_e+kH_e\leq0$',
          r'Pointwise: $\mathcal{L}H_e+\alpha(H_e+\varepsilon)\leq0$',
          r'Exponential: $\mathcal{L}H_e\leq0$',
          r'Rational: $\mathcal{L}H_r\leq0$',
          r'Reciprocal: $\mathcal{L}B_R\leq-k_Rh$']
names = ['Nominal', 'Deterministic', 'Stochastic zeroing', 'Expectation',
         'Finite trajectory', 'Pointwise (finite bound)', 'Exponential (infinite)',
         'Rational (infinite)', 'Reciprocal (a.s.)']
colors = ['#667085', '#2563a6', '#0e7490', '#be7c21', '#20864b',
          '#a24583', '#7651b3', '#b65b26', '#c13f55']


# Nominal stabilizing controller
def u_nom(x):
    return -K_p*(x-x_d)


# Optimal control for each differential-operator constraint
# Pass parameters explicitly so the sweep does not change the baselines.
def u(x, safety_notion, u_nominal, l, q, k, eps):
    d_squared = np.sum((x-P)**2, axis=1)
    h_ = R**2-d_squared
    a_vec = -2*(x-P)

    if safety_notion == 'expectation':
        b = np.full(len(x), 2*sigma**2)
    elif safety_notion == 'finite':
        # Very large positive terms make the constraint inactive.
        # Limit the exponent to avoid floating-point overflow.
        b = 2*sigma**2*(1-l*d_squared)+k/l*(np.exp(np.minimum(-l*h_,700))-1)
    elif safety_notion == 'pointwise':
        exponent = np.log1p(-eps)-l*h_
        b = 2*sigma**2*(1-l*d_squared)+alpha/l*(np.exp(np.minimum(exponent,700))-1)
    elif safety_notion == 'exponential':
        b = 2*sigma**2*(1-l*d_squared)
    elif safety_notion == 'rational':
        b = 2*sigma**2*(1-(q+1)*d_squared/(a-h_))
    elif safety_notion == 'almost sure':
        if np.any(h_ >= 0):
            raise ValueError('Outside reciprocal barrier domain')
        b = 2*sigma**2*(1+2*d_squared/h_)-k_r*h_**3
    elif safety_notion == 'nominal':
        return u_nominal
    elif safety_notion == 'zeroing':
        b = 2*sigma**2-k*h_
    elif safety_notion == 'deterministic':
        b = -k*h_
    else:
        raise ValueError('Invalid safety notion')

    # Closed-form QP solution for all realizations
    a_dot_u = np.sum(a_vec*u_nominal, axis=1)
    a_norm_squared = 4*d_squared
    if np.any((a_norm_squared == 0) & (b < 0)):
        raise ValueError('Infeasible QP')
    correction = np.zeros(len(x))
    nonzero = a_norm_squared > 0
    correction[nonzero] = np.maximum(0,a_dot_u[nonzero]-b[nonzero])/a_norm_squared[nonzero]
    u_opt = u_nominal-correction[:,None]*a_vec
    return u_opt


# Simulate all realizations together, storing only the first 1000 paths.
def simulate(timestep,T,x0,safety_notion,N_trajectories,l,q,k,eps,save_paths,noise_dt=None):
    dt = timestep
    N_steps = int(round(T/dt))
    x = np.zeros((N_trajectories,2))
    x[:] = x0
    n_saved = min(N_plot,N_trajectories) if save_paths else 0
    Y = np.zeros((N_steps+1,n_saved,2))
    Y[0] = x[:n_saved]
    p_safe = np.zeros(N_steps+1)
    p_trajectory = np.zeros(N_steps+1)
    expected_h = np.zeros(N_steps+1)
    safe_traj = h(x) < 0
    p_safe[0] = np.mean(safe_traj)
    p_trajectory[0] = p_safe[0]
    expected_h[0] = np.mean(h(x))
    reciprocal_failed = np.zeros(N_trajectories,dtype=bool)
    control_effort = 0.0
    max_control = 0.0

    for j in range(N_steps):
        if safety_notion == 'almost sure':
            # Nominal continuation after leaving reciprocal domain.
            reciprocal_failed[h(x)>=0] = True
            active = ~reciprocal_failed
            u_j = u_nom(x)
            u_j[active] = u(x[active],safety_notion,u_j[active],l,q,k,eps)
        else:
            u_j = u(x,safety_notion,u_nom(x),l,q,k,eps)

        u_squared = np.sum(u_j**2,axis=1)
        control_effort += dt*np.mean(u_squared)
        max_control = max(max_control,np.sqrt(np.max(u_squared)))
        if noise_dt is None:
            xi = rng.normal(0,1,size=(N_trajectories,2))
        else:
            # Sum fine Brownian increments to couple the different grids.
            ratio = int(round(dt/noise_dt))
            if not np.isclose(ratio*noise_dt,dt):
                raise ValueError('Time step must be a multiple of noise_dt')
            xi = rng.normal(0,1,size=(ratio,N_trajectories,2)).sum(axis=0)/np.sqrt(ratio)
        x = x+dt*u_j+sigma*np.sqrt(dt)*xi
        Y[j+1] = x[:n_saved]

        # Safety at every sampled time, including the final state.
        h_values = h(x)
        safe_points = h_values < 0
        safe_traj = safe_traj & safe_points
        p_safe[j+1] = np.mean(safe_points)
        p_trajectory[j+1] = np.mean(safe_traj)
        expected_h[j+1] = np.mean(h_values)

    final_error = np.mean(np.linalg.norm(x-x_d,axis=1))
    in_view = np.mean((np.abs(x[:,0])<=6)&(np.abs(x[:,1])<=4.5))
    return Y,p_safe,p_trajectory,expected_h,final_error,control_effort,max_control,in_view


# Monte Carlo: common Brownian increments for every experiment.
def MonteCarlo(N_trajectories,safety_notion,l,q,k,eps,save_paths=False):
    global rng
    rng = np.random.default_rng(random_seed)
    return simulate(delta_t,T,x_0,safety_notion,N_trajectories,l,q,k,eps,save_paths)


# Theoretical bounds, conditional on the continuous-time assumptions.
def bounds(safety_notion,l,q,k,eps):
    eps_0 = 1-np.exp(l*h(x_0))
    if safety_notion == 'finite':
        return eps_0*np.exp(-k*T),eps_0*np.exp(-k*T),'finite trajectory'
    elif safety_notion == 'pointwise':
        # H_e >= -1 implies L H_e + alpha*(1-eps)*H_e <= 0.
        return eps_0*np.exp(-alpha*(1-eps)*T),min(eps_0,eps),'infinite pointwise'
    elif safety_notion == 'exponential':
        return eps_0,eps_0,'infinite trajectory'
    elif safety_notion == 'rational':
        eps_r = 1-(a/(a-h(x_0)))**q
        return eps_r,eps_r,'infinite trajectory'
    elif safety_notion == 'almost sure':
        return 1.0,1.0,'almost sure trajectory'
    else:
        return np.nan,np.nan,'no probability bound derived'


# Tune to a common finite trajectory lower bound p over [0,T].
def parameters(safety_notion,p):
    l_new,q_new,k_new,eps_new = l,q,k,p
    if safety_notion == 'finite':
        # Choose eps_0 = sqrt(p), exp(-k*T) = sqrt(p).
        eps_new = np.sqrt(p)
        k_new = -np.log(p)/(2*T)
        l_new = np.log1p(-eps_new)/h(x_0)
    elif safety_notion == 'pointwise':
        # Find eps such that eps*exp(-alpha*(1-eps)*T) = p.
        low = p
        high = 1.0
        for j in range(60):
            mid = (low+high)/2
            if mid*np.exp(-alpha*(1-mid)*T) < p:
                low = mid
            else:
                high = mid
        eps_new = (low+high)/2
        l_new = np.log1p(-eps_new)/h(x_0)
    elif safety_notion == 'exponential':
        l_new = np.log1p(-p)/h(x_0)
    elif safety_notion == 'rational':
        q_new = np.log1p(-p)/np.log(a/(a-h(x_0)))
    return l_new,q_new,k_new,eps_new


# Summarize one experiment.
def result_row(safety_notion,l,q,k,eps,output):
    Y,p_safe,p_trajectory,expected_h,error,effort,max_u,in_view = output
    bound,native_bound,event = bounds(safety_notion,l,q,k,eps)
    return [safety_notion,bound,native_bound,event,l,q,k,eps,np.min(p_safe),
            p_trajectory[-1],p_safe[-1],error,effort,max_u,expected_h[-1],in_view]


# Plot one spatial subplot per original differential-operator constraint.
def plot():
    fig,axs = plt.subplots(3,3,figsize=(14,11),constrained_layout=True)
    theta = np.linspace(0,2*np.pi,300)
    baseline_results = []
    t = np.arange(int(round(T/delta_t))+1)*delta_t
    curves = [t]
    headers = ['time']
    for i in range(len(safety_notions)):
        safety_notion = safety_notions[i]
        print('Original parameters:',safety_notion,flush=True)
        output = MonteCarlo(N,safety_notion,l,q,k,eps,True)
        row = result_row(safety_notion,l,q,k,eps,output)
        baseline_results.append(row)
        curves.extend([output[1],output[2],output[3]])
        headers.extend([safety_notion+'_'+name for name in ['pointwise','trajectory','expected_h']])
        Y = output[0]
        ax = axs[i//3,i%3]
        # First 1000 paths; transparent lines reveal overlap.
        paths = Y[::plot_stride].swapaxes(0,1)
        lines = LineCollection(paths,colors=colors[i],linewidths=0.5,alpha=trajectory_alpha)
        ax.add_collection(lines)
        ax.fill(P[0]+R*np.cos(theta),P[1]+R*np.sin(theta),color='#e8b7b7',alpha=0.35)
        ax.plot(P[0]+R*np.cos(theta),P[1]+R*np.sin(theta),color='#a62e32',linewidth=1.3)
        ax.plot(*x_0,'ko',markersize=4)
        ax.plot(*x_d,'k*',markersize=9)
        ax.set(xlim=(-6,6),ylim=(-4.5,4.5),aspect='equal',xlabel='$x_1$ [m]',ylabel='$x_2$ [m]')
        ax.set_title(titles[i],fontsize=11)
        ax.grid(alpha=0.15)
        bound_text = 'No derived probability bound' if np.isnan(row[1]) else f'8 s trajectory bound: {100*row[1]:.2f}%'
        if safety_notion == 'pointwise':
            bound_text += f'\nNative pointwise bound: {100*row[2]:.2f}%'
        ax.text(0.025,0.97,bound_text+f'\nGrid survival: {100*row[9]:.2f}%\nFinal in view: {100*row[15]:.1f}%',
                transform=ax.transAxes,va='top',fontsize=8,
                bbox=dict(facecolor='white',alpha=0.92,edgecolor='none',pad=3))
        del output,Y,paths
    fig.suptitle(f'Original parameters — first {min(N,N_plot):,} of {N:,} realizations per controller',fontsize=16)
    fig.savefig(output_folder/'trajectories_2d.png',dpi=180)
    plt.close(fig)
    np.savetxt(output_folder/"probabilities.csv",np.column_stack(curves),delimiter=",",header=",".join(headers),comments="")
    return baseline_results


# Parameter sweep, without additional spatial plots.
def sweep():
    sweep_results = []
    for safety_notion in ['finite','pointwise','exponential','rational']:
        for p in probability_levels:
            l_new,q_new,k_new,eps_new = parameters(safety_notion,p)
            print('Sweep:',safety_notion,p,flush=True)
            output = MonteCarlo(N,safety_notion,l_new,q_new,k_new,eps_new)
            row = result_row(safety_notion,l_new,q_new,k_new,eps_new,output)
            sweep_results.append(row)
            del output
    return sweep_results


# One-dimensional curves against the same certified trajectory bound.
def plot_sweep(baseline_results,sweep_results):
    fig,axs = plt.subplots(2,2,figsize=(14,10))
    fig.subplots_adjust(left=0.09,right=0.98,bottom=0.10,top=0.82,wspace=0.28,hspace=0.42)
    metrics = [9,8,11,12]
    labels = ['Sampled trajectory safety [%]','Minimum sampled pointwise safety [%]',
              'Mean terminal error [m]','Mean integrated squared input [m²/s]']
    # Logarithmic failure-probability spacing separates high probabilities.
    # The reference slots at either end are not numeric bound values.
    xs = -np.log10(1-np.array(probability_levels))
    reference_x = -0.25
    reciprocal_x = 4.65
    for panel in range(4):
        ax = axs[panel//2,panel%2]
        metric = metrics[panel]
        factor = 100 if panel < 2 else 1
        for safety_notion in ['finite','pointwise','exponential','rational']:
            i = safety_notions.index(safety_notion)
            rows = [row for row in sweep_results if row[0]==safety_notion]
            x_values = [-np.log10(1-row[1]) for row in rows]
            y_values = [factor*row[metric] for row in rows]
            ax.plot(x_values,y_values,'o-',color=colors[i],linewidth=1.8,markersize=4)
        for i in range(4):
            ax.plot(reference_x+(i-1.5)*0.065,factor*baseline_results[i][metric],'s',color=colors[i],markersize=6)
        ax.plot(reciprocal_x,factor*baseline_results[-1][metric],'D',color=colors[-1],markersize=7)
        if panel == 0:
            ax.plot(xs,100*np.array(probability_levels),'k--',linewidth=1,alpha=0.65)
        if panel >= 2:
            ax.set_yscale('log')
        ax.axvline(0.07,color='0.8',linewidth=1)
        ax.axvline(4.35,color='0.8',linewidth=1)
        ticks = [reference_x,*xs,reciprocal_x]
        tick_labels = ['No bound','50%','75%','90%','95%','99%','99.9%','99.99%','100%*']
        ax.set_xticks(ticks,tick_labels,rotation=30,ha='right')
        ax.set_xlim(-0.58,4.92)
        ax.set_ylabel(labels[panel])
        ax.grid(alpha=0.18)
        ax.set_xlabel('Analytical trajectory lower bound over 8 s')
    handles = [Line2D([0],[0],color=colors[i],marker=('s' if i<4 else 'D' if i==8 else 'o'),
                       linestyle=('None' if i<4 or i==8 else '-'),label=names[i]) for i in range(9)]
    handles.append(Line2D([0],[0],color='k',linestyle='--',label='Analytical lower bound'))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(0.5,0.925),ncol=5,fontsize=10,frameon=False)
    fig.suptitle('Safety–performance trade-off | common finite-horizon trajectory event\n'
                 '*Reciprocal benchmark: conditional continuous-time guarantee; reference slots not on log scale',fontsize=14,y=0.985)
    fig.savefig(output_folder/'bound_sweep_1d.png',dpi=180)
    plt.close(fig)


# Save numerical tables to CSV.
def save_results(filename,results):
    with open(output_folder/filename,'w',newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['controller','trajectory_bound_T','native_bound','native_event',
                         'lambda','q','k','eps','min_pointwise','trajectory_final','pointwise_final',
                         'mean_final_error','mean_control_effort','max_sampled_control','expected_h_final','final_fraction_in_view'])
        writer.writerows(results)


# Optional time-step sensitivity study; same fine Brownian increments.
# Run python single_integrator.py --sensitivity to run this study alone.
def timestep_sensitivity():
    global rng
    N_test = 2000
    rows = []
    for safety_notion in ['finite','rational','almost sure']:
        for dt in [.01,.005,.0025,.001]:
            rng = np.random.default_rng(random_seed)
            result = simulate(dt,T,x_0,safety_notion,N_test,l,q,k,eps,False,noise_dt=.0005)
            Y,p_safe,p_traj,expected_h,error,effort,max_u,in_view = result
            rows.append([safety_notion,dt,N_test,p_traj[-1],p_safe.min(),error,effort,max_u])
            print(safety_notion,dt,p_traj[-1],flush=True)
    with open(output_folder/'timestep_sensitivity.csv','w',newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['controller','dt','N','trajectory_final','min_pointwise','mean_final_error','mean_control_effort','max_sampled_control'])
        writer.writerows(rows)


if __name__ == '__main__':
    output_folder.mkdir(exist_ok=True)
    if '--sensitivity' in sys.argv:
        timestep_sensitivity()
    else:
        baseline_results = plot()
        save_results('original_parameters.csv',baseline_results)
        sweep_results = sweep()
        save_results('bound_sweep.csv',sweep_results)
        plot_sweep(baseline_results,sweep_results)
