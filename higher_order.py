import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import csv
from pathlib import Path


# Stochastic double integrator:
# dp = v dt, dv = u dt + sigma dW

# Simulation parameters
x_0 = np.array([-2.0, 0.0])
x_d = np.array([3.0, 0.0])
v_0 = np.array([0.0, 0.0])
P = np.array([0.0, 0.0])
R = 1.0
sigma = 0.6
K_p = 0.8
K_d = 1.6
gamma = 1.0
l = 0.5
k = 0.15
T = 8.0
delta_t = 0.005
N = 10000
N_plot = 1000
plot_stride = 8
trajectory_alpha = 0.045
random_seed = 20261130
rng = np.random.default_rng(random_seed)
output_folder = Path('higher_order_results')


# Original position barrier
# x and v have one row for each realization.
def h(x):
    return R**2-np.sum((x-P)**2, axis=-1)


# Auxiliary higher-order barrier: h_1 = Lh + gamma*h
def h_1(x, v):
    return -2*np.sum((x-P)*v, axis=-1)+gamma*h(x)


# Nominal PD controller (acceleration)
def u_nom(x, v):
    return -K_p*(x-x_d)-K_d*v


# Optimal control based on the auxiliary stochastic barrier
# H_1 = exp(l*h_1)-1. Only called before auxiliary exit.
def u(x, v, safety_notion, u_nominal):

    if safety_notion == 'nominal':
        return u_nominal

    z = x-P
    d_squared = np.sum(z**2, axis=1)
    v_squared = np.sum(v**2, axis=1)
    z_dot_v = np.sum(z*v, axis=1)
    h_1_value = h_1(x, v)
    a_vec = -2*z

    # L H_1 <= 0
    b = 2*v_squared+2*gamma*z_dot_v-2*l*sigma**2*d_squared

    if safety_notion == 'finite':
        # L H_1 + k H_1 <= 0
        # A very large positive exponential makes the QP inactive.
        b = b+k/l*np.expm1(np.minimum(-l*h_1_value, 700))

    elif safety_notion != 'infinite':
        raise ValueError('Invalid safety notion')

    # Closed-form solution of a_vec.T @ u <= b
    a_dot_u = np.sum(a_vec*u_nominal, axis=1)
    a_squared = np.sum(a_vec**2, axis=1)

    if np.any((a_squared == 0) & (b < 0)):
        raise ValueError('Infeasible QP')

    correction = np.zeros(len(x))
    nonzero = a_squared > 0
    correction[nonzero] = np.maximum(0, a_dot_u[nonzero]-b[nonzero])/a_squared[nonzero]
    u_opt = u_nominal-correction[:, None]*a_vec

    # Check the differential-operator inequality in its affine form.
    if np.any(np.sum(a_vec*u_opt, axis=1)-b > 1e-8*(1+np.abs(b))):
        raise RuntimeError('Control constraint violated numerically')

    return u_opt


# Simulate all realizations at the same time.
# Store only the first N_plot trajectories to reduce memory consumption.
def simulate(timestep, T, x0, v0, safety_notion, N_trajectories):

    dt = timestep
    N_steps = int(round(T/dt))
    N_saved = min(N_plot, N_trajectories)

    x = np.zeros((N_trajectories, 2))
    v = np.zeros((N_trajectories, 2))
    x[:] = x0
    v[:] = v0

    Y = np.zeros((N_steps+1, N_saved, 2))
    Y[0] = x[:N_saved]

    p_safe = np.zeros(N_steps+1)
    p_trajectory = np.zeros(N_steps+1)
    p_auxiliary = np.zeros(N_steps+1)
    expected_h = np.zeros(N_steps+1)

    safe_traj = h(x) < 0
    # Strict auxiliary interior, as in the trajectory theorem.
    safe_aux = h_1(x, v) < 0
    p_safe[0] = np.mean(safe_traj)
    p_trajectory[0] = p_safe[0]
    p_auxiliary[0] = np.mean(safe_aux)
    expected_h[0] = np.mean(h(x))

    control_effort = 0.0
    max_control = 0.0

    for j in range(N_steps):

        u_j = u_nom(x, v)

        if safety_notion != 'nominal':
            # The theorem only requires the constraint before first exit.
            # After a detected auxiliary or physical exit, use nominal PD.
            active = safe_aux & safe_traj
            u_j[active] = u(x[active], v[active], safety_notion, u_j[active])

        u_squared = np.sum(u_j**2, axis=1)
        control_effort += dt*np.mean(u_squared)
        max_control = max(max_control, np.sqrt(np.max(u_squared)))

        xi = rng.normal(0, 1, size=(N_trajectories, 2))

        # Euler-Maruyama: the position uses the OLD velocity.
        x = x+dt*v
        v = v+dt*u_j+sigma*np.sqrt(dt)*xi

        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(v)):
            raise FloatingPointError('Nonfinite state')

        Y[j+1] = x[:N_saved]

        safe_points = h(x) < 0
        safe_traj = safe_traj & safe_points
        safe_aux = safe_aux & (h_1(x, v) < 0)

        p_safe[j+1] = np.mean(safe_points)
        p_trajectory[j+1] = np.mean(safe_traj)
        p_auxiliary[j+1] = np.mean(safe_aux)
        expected_h[j+1] = np.mean(h(x))

    # For this explicit Euler position update and gamma*dt <= 1,
    # auxiliary survival implies physical survival on the grid.
    if gamma*dt <= 1 and h(x0) < 0 and h_1(x0, v0) < 0:
        assert np.all(p_auxiliary <= p_trajectory+1e-12)
    assert np.all(np.diff(p_trajectory) <= 1e-12)
    assert np.all(p_trajectory <= p_safe+1e-12)

    final_error = np.mean(np.linalg.norm(x-x_d, axis=1))

    return Y, p_safe, p_trajectory, p_auxiliary, expected_h, final_error, control_effort, max_control


# Monte Carlo: reset the seed so the same disturbances are used.
def MonteCarlo(N_trajectories, safety_notion):
    global rng
    rng = np.random.default_rng(random_seed)
    return simulate(delta_t, T, x_0, v_0, safety_notion, N_trajectories)


# Continuous-time theoretical lower bound on trajectory safety.
# Applies to both auxiliary survival and physical position survival,
# subject to the assumptions in the report.
def probability_bound(t, safety_notion):
    eps_0 = -np.expm1(l*h_1(x_0, v_0))
    if safety_notion == 'finite':
        return eps_0*np.exp(-k*t)
    elif safety_notion == 'infinite':
        return eps_0*np.ones_like(t)
    else:
        return np.full_like(t, np.nan)


# 2D trajectory subplots and probability comparisons
def plot():

    output_folder.mkdir(exist_ok=True)
    safety_notions = ['nominal', 'finite', 'infinite']
    titles = ['Nominal PD',
              r'$\mathcal{L}H_1+kH_1\leq0$',
              r'$\mathcal{L}H_1\leq0$']
    colors = ['#687789', '#16876e', '#7651ad']
    t = np.arange(int(round(T/delta_t))+1)*delta_t
    theta = np.linspace(0, 2*np.pi, 300)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.8), constrained_layout=True)
    fig_prob, axs_prob = plt.subplots(1, 3, figsize=(14, 4.1), sharey=True, constrained_layout=True)
    rows = []
    curves = [t]
    headers = ['time']

    for i in range(len(safety_notions)):
        safety_notion = safety_notions[i]
        print('Simulating:', safety_notion, flush=True)
        Y, p_safe, p_trajectory, p_auxiliary, expected_h, error, effort, max_u = MonteCarlo(N, safety_notion)
        bound = probability_bound(t, safety_notion)

        # First 1000 trajectories, with transparent lines.
        # Downsampling is only for plotting, never for safety calculations.
        ax = axs[i]
        paths = Y[::plot_stride].swapaxes(0, 1)
        ax.add_collection(LineCollection(paths, colors=colors[i], linewidths=0.5, alpha=trajectory_alpha))
        ax.fill(P[0]+R*np.cos(theta), P[1]+R*np.sin(theta), color='#e9b5b5', alpha=0.55)
        ax.plot(P[0]+R*np.cos(theta), P[1]+R*np.sin(theta), color='#aa3333')
        ax.plot(*x_0, 'ko', markersize=4)
        ax.plot(*x_d, 'k*', markersize=9)
        ax.set_title(titles[i])
        ax.set(xlim=(-7, 7), ylim=(-5, 5), xlabel='$p_1$ [m]', ylabel='$p_2$ [m]', aspect='equal')
        ax.grid(alpha=0.15)
        ax.text(0.03, 0.97, f'Position survival: {p_trajectory[-1]:.2%}\nAuxiliary survival: {p_auxiliary[-1]:.2%}',
                transform=ax.transAxes, va='top', fontsize=9, bbox=dict(facecolor='white', edgecolor='none', alpha=0.9))

        # Probability curves. Only the auxiliary trajectory (not its
        # pointwise probability) implies position trajectory safety.
        ax = axs_prob[i]
        ax.plot(t, p_safe, color=colors[i], linestyle=':', label='Position pointwise')
        ax.plot(t, p_trajectory, color=colors[i], linewidth=2, label='Position trajectory')
        ax.plot(t, p_auxiliary, color='#536176', label='Auxiliary trajectory')
        if safety_notion != 'nominal':
            ax.plot(t, bound, 'k--', label='Analytical lower bound')
        ax.set(title=titles[i], xlabel='Time [s]', ylim=(0, 1.04))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, loc='lower left')

        margin = np.min(p_auxiliary-bound) if safety_notion != 'nominal' else np.nan
        in_view = np.mean((np.abs(Y[-1,:,0]) <= 7) & (np.abs(Y[-1,:,1]) <= 5))
        rows.append([safety_notion, bound[-1], p_safe.min(), p_trajectory[-1], p_auxiliary[-1], error, effort, max_u, margin, in_view])
        print('  Bound:', bound[-1], 'Position survival:', p_trajectory[-1], 'Auxiliary survival:', p_auxiliary[-1], 'Mean terminal error:', error, flush=True)
        curves.extend([p_safe, p_trajectory, p_auxiliary, expected_h, bound])
        headers.extend([safety_notion+'_'+s for s in ['pointwise','trajectory','auxiliary','expected_h','bound']])
        del Y, paths

    fig.suptitle(f'Higher-order stochastic CBFs | first {min(N,N_plot):,} of {N:,} paths')
    axs_prob[0].set_ylabel('Probability')
    fig_prob.suptitle('Higher-order safety: sampled probabilities and continuous-time bounds')
    fig.savefig(output_folder/'higher_order_trajectories.png', dpi=200)
    fig_prob.savefig(output_folder/'higher_order_probabilities.png', dpi=200)

    with open(output_folder/'summary.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['controller','theoretical_bound_T','minimum_pointwise','position_survival_T','auxiliary_survival_T','mean_terminal_error_m','mean_control_effort','max_sampled_acceleration','minimum_auxiliary_bound_margin','fraction_plotted_endpoints_in_view'])
        writer.writerows(rows)
    np.savetxt(output_folder/'probabilities.csv', np.column_stack(curves), delimiter=',', header=','.join(headers), comments='')
    plt.close(fig)
    plt.close(fig_prob)


if __name__ == '__main__':
    plot()
