import numpy as np
import matplotlib.pyplot as plt
from params import dx, dt, xmax, wpe, dt_skip, fps, interval, fontsize, \
    s, bounds, bins, nt, xmin, nx, Tmax, wce0, wci0, Tmax
import os
from matplotlib.animation import FuncAnimation, PillowWriter
from disp import dispersion_relation, fluctuation_profile

n = 128/2
wmax = 2*np.pi*n/(nt*dt)


def dispersion_plot_m(field, r_grid, dt, save_path,
                      mode, mmax=10, wmax=5.0):

    nt, nr, ny = field.shape

    # ===============================
    # Remove stationary component
    # ===============================
    f = field - np.mean(field, axis=0, keepdims=True)

    # ===============================
    # Azimuthal Fourier transform
    # ===============================
    f_m = np.fft.fft(f, axis=2) / ny

    m = np.fft.fftfreq(ny, d=1.0 / ny)

    # ===============================
    # Temporal Fourier transform
    # ===============================
    f_wm = np.fft.ifft(f_m, axis=0)

    w = 2.0 * np.pi * np.fft.fftfreq(nt, d=dt)

    # ===============================
    # Radial integration
    # ===============================
    weight = r_grid.copy()

    # Trapezoidal rule for integer radial grid
    if nr == nx + 1:
        weight[0] *= 0.5
        weight[-1] *= 0.5

    power = np.sum(
        np.abs(f_wm)**2 * weight[None, :, None],
        axis=1
    ) / np.sum(weight)

    # ===============================
    # FFT shift
    # ===============================
    m = np.fft.fftshift(m)
    w = np.fft.fftshift(w)

    power = np.fft.fftshift(power, axes=(0, 1))

    # ===============================
    # Select plotting range
    # ===============================
    mask_m = np.abs(m) <= mmax
    mask_w = (w >= 0) & (w <= wmax)

    m = m[mask_m]
    w = w[mask_w]

    power = power[mask_w][:, mask_m]

    # ===============================
    # Normalization
    # ===============================
    power /= max(np.max(power), 1.0e-300)

    power = 10.0 * np.log10(
        np.maximum(power, 1.0e-12)
    )

    # ===============================
    # Plot PIC spectrum
    # ===============================
    fig, ax = plt.subplots(figsize=(8, 6))

    pcm = ax.pcolormesh(
        m, w, power,
        shading='auto',
        cmap='jet',
        vmin=-60,
        vmax=0
    )

    # ===============================
    # Theoretical dispersion relation
    # ===============================
    xi = np.linspace(1e-5, 10.0, 10000)
    omega = np.linspace(1e-5, wmax, 50000)

    for i, mi in enumerate(m.astype(int)):

        xi_m, w_tm, eta_m, w_te = dispersion_relation(
            xmin, xmax, xi, omega, mi
        )

        if mode == 'TM':
            w_theory = w_tm
        elif mode == 'TE':
            w_theory = w_te
        else:
            raise ValueError("mode must be TM or TE")

        ax.scatter(
            np.full_like(w_theory, mi),
            w_theory,
            s=25,
            facecolors='none',
            edgecolors='white',
            linewidths=1.2,
            label='Theory' if i == 0 else None
        )

    # ===============================
    # Plot settings
    # ===============================
    ax.set_xlabel(r'$m$', fontsize=25)
    ax.set_ylabel(r'$\omega/\omega_{pe}$', fontsize=25)

    ax.set_title(f'{mode} mode', fontsize=25)

    ax.set_xlim(-mmax - 0.5, mmax + 0.5)
    ax.set_ylim(0, wmax)

    ax.set_xticks(np.arange(-mmax, mmax + 1, 5))
    ax.tick_params(labelsize=18)

    ax.legend(fontsize=15, loc='upper right')

    cbar = fig.colorbar(pcm, ax=ax)
    cbar.set_label('Power [dB]', fontsize=20)
    cbar.ax.tick_params(labelsize=15)

    fig.tight_layout()

    fig.savefig(
        os.path.join(save_path, f'{mode}_wm.png'),
        dpi=300,
        bbox_inches='tight'
    )

    plt.close(fig)


def radial_projection(field_m, fm, r_grid):

    weight = np.asarray(r_grid, dtype=float).copy()

    # Trapezoidal rule for integer radial grid
    if len(r_grid) == nx + 1:
        weight[0] *= 0.5
        weight[-1] *= 0.5

    # Normalization
    norm = np.sum(
        weight[None, :] * np.abs(fm)**2,
        axis=1
    )

    # Radial projection
    amp = (
        field_m @ (weight[None, :] * fm.conj()).T
    ) / norm[None, :]

    return amp


def dispersion_plot_T(field, r_grid, dt, save_path,
                      mode, m=0, Tmax=5.0, wmax=5.0):

    nt, nr, ny = field.shape

    # ===============================
    # Remove stationary component
    # ===============================
    field = field - np.mean(
        field, axis=0, keepdims=True
    )

    # ===============================
    # Azimuthal Fourier transform
    # ===============================
    f_m = np.fft.fft(field, axis=2) / ny

    modes = np.fft.fftfreq(ny, d=1.0 / ny)

    if m not in modes:
        raise ValueError("Invalid azimuthal mode")

    im = np.where(modes == m)[0][0]

    field_m = f_m[:, :, im]

    # ===============================
    # Theoretical dispersion relation
    # ===============================
    xi = np.linspace(1e-5, Tmax, 10000)
    omega = np.linspace(1e-5, wmax, 50000)

    xi_m, w_tm, eta_m, w_te = dispersion_relation(
        xmin, xmax, xi, omega, m
    )

    # ===============================
    # Select TM or TE mode
    # ===============================
    if mode == 'TM':

        Tm = xi_m
        wm = w_tm
        component = 'ez'

    elif mode == 'TE':

        Tm = eta_m
        wm = w_te
        component = 'bz'

    else:
        raise ValueError("mode must be TM or TE")

    # Select plotting range
    mask = (Tm <= Tmax) & (wm <= wmax)

    Tm = Tm[mask]
    wm = wm[mask]

    if len(Tm) == 0:
        raise ValueError("No eigenmodes found")

    # ===============================
    # Sort radial eigenvalues
    # ===============================
    order = np.argsort(Tm)

    Tm = Tm[order]
    wm = wm[order]

    # ===============================
    # Radial eigenfunctions
    # ===============================
    fm = []

    for T, w in zip(Tm, wm):

        fields = fluctuation_profile(
            xmin,
            r_grid,
            m,
            w,
            T,
            mode
        )

        fm.append(fields[component])

    fm = np.array(fm)

    # ===============================
    # Radial projection
    # ===============================
    amp = radial_projection(
        field_m, fm, r_grid
    )

    # ===============================
    # Temporal Fourier transform
    # ===============================
    fft = np.fft.ifft(amp, axis=0)

    w = 2.0 * np.pi * np.fft.fftfreq(
        nt, d=dt
    )

    # ===============================
    # Power spectrum
    # ===============================
    power = np.abs(fft)**2

    mask_w = (w >= 0) & (w <= wmax)

    w = w[mask_w]
    power = power[mask_w, :]

    power /= max(np.max(power), 1e-300)

    power = 10.0 * np.log10(
        np.maximum(power, 1e-12)
    )

    # ===============================
    # Plot PIC spectrum
    # ===============================
    fig, ax = plt.subplots(figsize=(8, 6))

    # Each column corresponds to an eigenfunction
    columns = np.arange(len(Tm))

    pcm = ax.pcolormesh(
        columns,
        w,
        power,
        shading='nearest',
        cmap='jet',
        vmin=-60,
        vmax=0
    )

    # ===============================
    # Theoretical eigenfrequencies
    # ===============================
    ax.scatter(
        columns,
        wm,
        s=40,
        facecolors='none',
        edgecolors='white',
        linewidths=1.5,
        label='Theory'
    )

    # ===============================
    # Plot settings
    # ===============================
    ax.set_xlabel(
        r'$Tc/\omega_{pe}$',
        fontsize=25
    )

    ax.set_ylabel(
        r'$\omega/\omega_{pe}$',
        fontsize=25
    )

    ax.set_title(
        rf'{mode} mode ($m={m}$)',
        fontsize=25
    )

    step = max(1, int(np.ceil(len(Tm) / 10)))

    ax.set_xticks(columns[::step])
    ax.set_xticklabels(
        [f'{T:.2f}' for T in Tm[::step]],
        rotation=45
    )

    ax.set_ylim(0, wmax)

    ax.tick_params(labelsize=18)

    ax.legend(
        fontsize=15,
        loc='upper right'
    )

    cbar = fig.colorbar(pcm, ax=ax)

    cbar.set_label(
        'Power [dB]',
        fontsize=20
    )

    cbar.ax.tick_params(labelsize=15)

    fig.tight_layout()

    fig.savefig(
        os.path.join(
            save_path,
            f'{mode}_wT_m{m}.png'
        ),
        dpi=300,
        bbox_inches='tight'
    )

    plt.close(fig)



def dispersion_plot(field, fm, Tm, Tm2, wt_m, index, save_path, title, label, flag):

    def amplitude(field, fm):
        norm = np.sum(index*fm**2, axis=1)
        nume = np.zeros((field.shape[0], fm.shape[0]))
        for i in range(field.shape[0]):
            for j in range(fm.shape[0]):
                nume[i,j] = np.sum(index*field[i, :] * fm[j])
        amp = nume / norm
        return amp

    amp = amplitude(field, fm)
    fft = np.fft.rfft(amp, axis=0)
    power = np.log10(np.abs(fft)/ amp.shape[0])
    w = np.fft.rfftfreq(amp.shape[0], d=dt)*2*np.pi

    fig, ax = plt.subplots(constrained_layout=True)

    pcm = ax.pcolormesh(Tm, w, power, shading='nearest')

    if flag:
        ax.scatter(Tm2, wt_m, c='black', s=3, label='$\\xi_m$')
    elif not flag:
        ax.scatter(np.repeat(Tm2, wt_m.shape[1]), wt_m.real.ravel(),
                    c='black', s=3, label='$\\eta_m$')

    ax.set_xlabel(r'$T_m c/\omega_{pe}$', fontsize=fontsize)
    ax.set_ylabel(r'$\omega/\omega_{pe}$', fontsize=fontsize)
    ax.set_title(rf'{title}', fontsize=fontsize)
    ax.set_xlim(0, Tmax)
    ax.set_ylim(0, wmax)
    ax.tick_params(axis='x', labelsize=fontsize - 2)
    ax.tick_params(axis='y', labelsize=fontsize - 2)
    cbar = fig.colorbar(pcm, ax=ax)
    cbar.ax.tick_params(labelsize=fontsize - 8)
    fig.savefig(os.path.join(save_path, f"{label}.png"))
    plt.close(fig)


def theory_plot(xi, w_xi, xi_m, w_xi_m, eta, w_eta, eta_m, w_eta_m, save_path, label):

    plt.scatter(xi, w_xi, s=0.1, c='black')
    plt.scatter(xi_m, w_xi_m, c='r', label='$\\xi_m$')
    plt.scatter(np.repeat(eta, w_eta.shape[1]), w_eta.real.ravel(),
                s=0.1, c='black')
    plt.scatter(np.repeat(eta_m, w_eta_m.shape[1]), w_eta_m.real.ravel(),
                c='blue', label='$\\eta_m$')
    plt.xlim(0, None)
    plt.ylim(0, wmax)
    plt.xlabel('$\\xi, \\eta \\,(*c/\\omega_{pe})$', fontsize=15)
    plt.ylabel('$\\omega / \\omega_{pe}$', fontsize=15)
    plt.title(f'$\\omega_{{ce}}/\\omega_{{pe}}={wce0}, \
            \\omega_{{ci}}/\\omega_{{pe}}={wci0}, \
            {xmin} \\leq r \\leq {xmax}$', fontsize=15)
    plt.tick_params(labelsize=15)
    plt.legend(fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f"{label}.png"))
    plt.close()

def field_plot(field, grid, save_path,
               title, label, xlabel,
               xlim=None, dt_save=dt):

    nt = field.shape[0]
    t = np.arange(nt) * dt_save

    vmax = max(np.max(np.abs(field)), 1.0e-15)

    fig, ax = plt.subplots(figsize=(8, 6))

    pcm = ax.pcolormesh(
        grid, t, field,
        shading='auto',
        cmap='RdBu_r',
        vmin=-vmax,
        vmax=vmax
    )

    ax.set_xlabel(xlabel, fontsize=fontsize)
    ax.set_ylabel(r'$t\omega_{pe}$', fontsize=fontsize)
    ax.set_title(title, fontsize=fontsize)

    if xlim is not None:
        ax.set_xlim(xlim)

    if xlabel == r'$\theta$':

        ax.set_xticks([
            0, np.pi/2, np.pi,
            3*np.pi/2, 2*np.pi
        ])

        ax.set_xticklabels([
            r'$0$', r'$\pi/2$', r'$\pi$',
            r'$3\pi/2$', r'$2\pi$'
        ])

    ax.tick_params(labelsize=fontsize - 2)

    cbar = fig.colorbar(pcm, ax=ax)
    cbar.ax.tick_params(labelsize=fontsize - 4)

    fig.tight_layout()

    fig.savefig(
        os.path.join(save_path, f'{label}.png'),
        dpi=300,
        bbox_inches='tight'
    )

    plt.close(fig)


def field_mode_plot(field, r_grid, save_path,
                    title, label, m=0):

    ny = field.shape[2]

    # Azimuthal Fourier transform
    f_m = np.fft.fft(field, axis=2) / ny

    modes = np.fft.fftfreq(ny, d=1.0 / ny)

    im = np.where(modes == m)[0][0]

    # Extract the specified mode
    f = f_m[:, :, im]

    field_plot(
        f.real,
        r_grid,
        save_path,
        title=title + rf' ($m={m}$)',
        label=f'{label}_m{m}_rt',
        xlabel=r'$r\omega_{pe}/c$'
    )

"""
def field_plot(field, save_path, title, label):

    fig, ax = plt.subplots(constrained_layout=True)
    nt = field.shape[0]
    h = ax.imshow(field, extent=[xmin, xmax, 0, nt*dt], origin='lower',
                  cmap='jet', aspect='auto')

    ax.set_xlabel(r'$r\,(\omega_{pe}/c)$', fontsize=fontsize)
    ax.set_ylabel(r'$\omega_{pe} t$', fontsize=fontsize)
    ax.set_title(rf'{title}', fontsize=fontsize)
    ax.tick_params(axis='x', labelsize=fontsize - 2)
    ax.tick_params(axis='y', labelsize=fontsize - 2)

    cbar = fig.colorbar(h, ax=ax)
    cbar.ax.tick_params(labelsize=fontsize - 8)

    fig.savefig(os.path.join(save_path, f"{label}.png"))
    plt.close(fig)
"""


def phase_speed(vx, vy, save_path, title, label, vmin=None, vmax=None):

    if vmin is None:
        vmin = np.min(vx)
    if vmax is None:
        vmax = np.max(vx)

    fig, ax = plt.subplots(constrained_layout=True)

    h = ax.hist2d(vx, vy, bins=bins, range=[[vmin, vmax], [vmin, vmax]],
                  cmap='jet', norm='log')

    ax.set_xlabel(r'$v_{xe}/c$', fontsize=fontsize)
    ax.set_ylabel(r'$v_{ye}/c$', fontsize=fontsize)
    ax.tick_params(axis='both', which='major', labelsize=fontsize - 2)
    ax.set_title(title, fontsize=fontsize)
    ax.set_aspect('equal')

    cbar = fig.colorbar(h[3], ax=ax)
    cbar.set_label('Particle count', fontsize=fontsize)
    cbar.ax.tick_params(labelsize=fontsize - 2)

    fig.savefig(os.path.join(save_path, f"{label}.png"))
    plt.close(fig)


def animation(x, y, save_name, xlabel='', ylabel='', xmin=None, xmax=None,
              ymin=None, ymax=None, select='hist'):

    fig, ax = plt.subplots(constrained_layout=True)
    if xmin is None:
        xmin = np.nanmin(x)
    if xmax is None:
        xmax = np.nanmax(x)
    if ymin is None:
        ymin = np.nanmin(y)
    if ymax is None:
        ymax = np.nanmax(y)

    updates = make_updates(fig, ax, x, y, xmin, xmax, ymin, ymax, xlabel,
                           ylabel, save_name)

    frames = range(0, nt, dt_skip)
    ani = FuncAnimation(fig, updates[f"{select}"], frames=frames,
                        interval=interval)

    if save_name.endswith(".gif"):
        ani.save(save_name, writer=PillowWriter(fps=fps))
    else:
        ani.save(save_name, fps=fps)

    plt.close(fig)

    return ani


def make_updates(fig, ax, x, y, xmin, xmax, ymin, ymax, xlabel, ylabel,
                 save_name):
    # png_prefix = save_name.rsplit('.', 1)[0]

    def update_hist(it):
        ax.clear()
        valid = ~(np.isnan(x[it]))
        hist, edges = np.histogram(x[it][valid], bins=100, density=True)
        vc = 0.5*(edges[:-1] + edges[1:])
        ax.plot(vc, hist)
        ax.set_xlabel(f"{xlabel}", fontsize=fontsize)
        ax.set_ylabel(f"{ylabel}", fontsize=fontsize)
        ax.tick_params(axis='both', which='major', labelsize=fontsize - 2)
        twpe = it * dt * wpe
        ax.set_title(f"$t\\omega_{{pe}} = {twpe:.2f}$", fontsize=fontsize)
        # nearest = round(twpe / 10) * 10
        # if abs(twpe - nearest) <= dt_skip * dt * wpe / 2:
        #     fig.savefig(
        #         f"{png_prefix}_{nearest:03.0f}.png",
        #         dpi=300
        #         )

    def update_raw(it):
        ax.clear()
        valid = ~(np.isnan(y[it]))
        ax.plot(x, y[it][valid])
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_xlabel(f"{xlabel}", fontsize=fontsize)
        ax.set_ylabel(f"{ylabel}", fontsize=fontsize)
        ax.tick_params(axis='both', which='major', labelsize=fontsize - 2)
        twpe = it * dt * wpe
        ax.set_title(f"$t\\omega_{{pe}} = {twpe:.2f}$", fontsize=fontsize)
        # nearest = round(twpe / 10) * 10
        # if abs(twpe - nearest) <= dt_skip * dt * wpe / 2:
        #     fig.savefig(
        #         f"{png_prefix}_{nearest:03.0f}.png",
        #         dpi=300
        #         )

    def update_phase(it):
        ax.clear()
        valid = ~(np.isnan(x[it]) | np.isnan(y[it]))
        ax.scatter(x[it][valid], y[it][valid], s=s, color="blue")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_xlabel(f"{xlabel}", fontsize=fontsize)
        ax.set_ylabel(f"{ylabel}", fontsize=fontsize)
        ax.tick_params(axis='both', which='major', labelsize=fontsize - 2)
        twpe = it * dt * wpe
        ax.set_title(f"$t\\omega_{{pe}} = {twpe:.2f}$", fontsize=fontsize)
        # nearest = round(twpe / 10) * 10
        # if abs(twpe - nearest) <= dt_skip * dt * wpe / 2:
        #     fig.savefig(
        #         f"{png_prefix}_{nearest:03.0f}.png",
        #         dpi=300
        #         )

    return {
        "hist": update_hist,
        "raw": update_raw,
        "phase": update_phase,
    }


def save_animation(save, index, dx, save_fig_path):

    # animation(index*dx, save["rhoe"], save_name=f"{save_fig_path}/rho_e.gif",
    #             xlabel='$x_e(*\\omega_{pe}/c)$', ylabel='$\\rho_e$',
    #             xmin=None, xmax=None, ymin=None, ymax=None,
    #             select='raw')
    # animation(index*dx, save["rhoi"], save_name=f"{save_fig_path}/rho_i.gif",
    #             xlabel='$x_i(*\\omega_{pe}/c)$', ylabel='$\\rho_i$',
    #             xmin=None, xmax=None, ymin=None, ymax=None,
    #             select='raw')
    animation(index*dx, save["rhoei"], save_name=f"{save_fig_path}/rho.gif",
                xlabel='$x(*\\omega_{pe}/c)$', ylabel='$\\rho$',
                xmin=None, xmax=None, ymin=None, ymax=None,
                select='raw')
    animation(index*dx, save["ex"], save_name=f"{save_fig_path}/ex.gif",
                xlabel='$x_e(*\\omega_{pe}/c)$', ylabel='$E_{x}$',
                xmin=None, xmax=None, ymin=None, ymax=None,
                select='raw')

    animation(index*dx, save["ey"], save_name=f"{save_fig_path}/ey.gif",
                    xlabel='$x_e(*\\omega_{pe}/c)$', ylabel='$E_{y}$',
                    xmin=None, xmax=None, ymin=None, ymax=None,
                    select='raw')

    animation(index*dx, save["ez"], save_name=f"{save_fig_path}/ez.gif",
                    xlabel='$x_e(*\\omega_{pe}/c)$', ylabel='$E_{z}$',
                    xmin=None, xmax=None, ymin=None, ymax=None,
                    select='raw')

    animation((index[:-1] + 0.5)*dx, save["by"][:, 1:-1], save_name=f"{save_fig_path}/by.gif",
                    xlabel='$x_e(*\\omega_{pe}/c)$', ylabel='$B_{y}$',
                    xmin=None, xmax=None, ymin=None, ymax=None,
                    select='raw')

    animation((index[:-1] + 0.5)*dx, save["bz"][:, 1:-1], save_name=f"{save_fig_path}/bz.gif",
                    xlabel='$x_e(*\\omega_{pe}/c)$', ylabel='$B_{z}$',
                    xmin=None, xmax=None, ymin=None, ymax=None,
                    select='raw')
    # animation(index*dx, save["phi"], save_name=f"{save_fig_path}/phi.gif",
    #             xlabel='$x_e(*\\omega_{pe}/c)$', ylabel='$\\phi$',
    #             xmin=None, xmax=None, ymin=None, ymax=None,
    #             select='raw')
    # velocity_e = np.sqrt(save["vx"]**2 + save["vy"]**2 + save["vz"]**2)
    # animation(velocity_e, save["vx"], save_name=f"{save_fig_path}/ve_f.gif",
    #             xlabel='$v_{e}(/c)$', ylabel='$f(v_{e})$',
    #             xmin=None, xmax=None, ymin=None, ymax=None,
    #             select='hist')
    # velocity_i = np.sqrt(save["vxi"]**2 + save["vyi"]**2 + save["vzi"]**2)
    # animation(velocity_i, save["vxi"], save_name=f"{save_fig_path}/vi_f.gif",
    #             xlabel='$v_{i}(/c)$', ylabel='$f(v_{i})$',
    #             xmin=None, xmax=None, ymin=None, ymax=None,
    #             select='hist')
    # animation(save["vx"], save["vy"], save_name=f"{save_fig_path}/vx-vy.gif",
    #             xlabel='$v_{xe}(/c)$', ylabel='$v_{ye}(/c)$',
    #             xmin=-0.5, xmax=0.5, ymin=-0.5, ymax=0.5,
    #             select='phase')
    # animation(save["x"]*dx, save["vx"], save_name=f"{save_fig_path}/x-vx.gif",
    #             xlabel='$x_e(*\\omega_{pe}/c)$', ylabel='$v_{xe}(/c)$',
    #             xmin=None, xmax=None, ymin=-0.5, ymax=0.5,
    #             select='phase')
    # animation(save["vxi"], save["vyi"], save_name=f"{save_fig_path}/vxi-vyi.gif",
    #             xlabel='$v_{xi}(/c)$', ylabel='$v_{yi}(/c)$',
    #             xmin=-0.25, xmax=0.25, ymin=-0.25, ymax=0.25,
    #             select='phase')
    # animation(save["xi"]*dx, save["vxi"], save_name=f"{save_fig_path}/xi-vxi.gif",
    #             xlabel='$x_i(*\\omega_{pe}/c)$', ylabel='$v_{xi}(/c)$',
    #             xmin=None, xmax=None, ymin=-0.25, ymax=0.25,
    #             select='phase')
def save_dispersion(save, index, dx, save_fig_path):

    r = index * dx
    rh = (index[:-1] + 0.5) * dx

    ez = save["ez"]
    bz = save["bz"][:, 1:-1, :]

    # ===============================
    # Azimuthal dispersion relation
    # ===============================
    dispersion_plot_m(
        ez, r, dt, save_fig_path,
        mode='TM',
        mmax=10,
        wmax=5.0
    )

    dispersion_plot_m(
        bz, rh, dt, save_fig_path,
        mode='TE',
        mmax=10,
        wmax=5.0
    )

    # ===============================
    # Radial dispersion relation
    # ===============================
    m_list = [-2, -1, 0, 1, 2]

    for m in m_list:

        dispersion_plot_T(
            ez, r, dt, save_fig_path,
            mode='TM',
            m=m,
            Tmax=5.0,
            wmax=5.0
        )

        dispersion_plot_T(
            bz, rh, dt, save_fig_path,
            mode='TE',
            m=m,
            Tmax=5.0,
            wmax=5.0
        )

"""
def save_dispersion(save, index, dx, save_fig_path):
    if xmin == 0:
        xi = np.linspace(0, Tmax, 10000)
        eta = np.linspace(0, Tmax, 10000)
    else:
        xi = np.linspace(0.01, Tmax, 10000)
        eta = np.linspace(0.01, Tmax, 10000)
    w_xi, w_xi_m, w_eta, w_eta_m, xi_m, eta_m = \
            dispersion_relation(xmin, xmax, xi, eta)
    r = index*dx
    rh = (index[:-1] + 0.5)*dx
    # TE mode
    ez_m = fluctuation_profile(xmin, xi_m, r, 0, 0)
    by_m = fluctuation_profile(xmin, xi_m, rh, 1, 0)
    # TM mode
    bz_m = fluctuation_profile(xmin, eta_m, rh, 0, 1)
    er_m = fluctuation_profile(xmin, eta_m, r, 1, 1)
    ey_m = er_m
    dispersion_plot(save["ez"], ez_m, xi_m, xi_m, w_xi_m, index, save_fig_path, title=r'$E_z(T_m,\omega)$',
                        label='Ez_wk', flag=True)
    dispersion_plot(save["by"][:, 1:-1], by_m, xi_m, xi_m, w_xi_m, index[:-1] + 0.5, save_fig_path,
                            title=r'$B_\theta(T_m,\omega)$', label='By_wk', flag=True)
    dispersion_plot(save["ex"], er_m, eta_m, eta_m, w_eta_m, index, save_fig_path, title=r'$E_r(T_m,\omega)$',
                            label='Ex_wk', flag=False)
    dispersion_plot(save["ey"], ey_m, eta_m, eta_m, w_eta_m, index, save_fig_path, title=r'$E_\theta(T_m,\omega)$',
                        label='Ey_wk', flag=False)
    dispersion_plot(save["bz"][:, 1:-1], bz_m, eta_m, eta_m, w_eta_m, index[:-1] + 0.5, save_fig_path,
                    title=r'$B_z(T_m,\omega)$', label='Bz_wk', flag=False)
    # dispersion_plot(save["ez"], ez_c, xi, xi_m, w_xi_m, index, save_fig_path, title=r'$E_z(T_m,\omega)$',
    #                         label='Ez_wk_c', flag=True)
    # dispersion_plot(save["ex"], bz_c, eta, eta_m, w_eta_m, index, save_fig_path, title=r'$E_r(T_m,\omega)$',
    #                         label='Ex_wk_c', flag=False)
    # dispersion_plot(save["ey"], bz_c, eta, eta_m, w_eta_m, index, save_fig_path, title=r'$E_\theta(T_m,\omega)$',
    #                     label='Ey_wk_c', flag=False)
    # dispersion_plot(save["by"][:, 1:-1], ez_c_h, xi, xi_m, w_xi_m, index[:-1] + 0.5, save_fig_path,
    #                     title=r'$B_\theta(T_m,\omega)$', label='By_wk_c', flag=True)
    # dispersion_plot(save["bz"][:, 1:-1], bz_c_h, eta, eta_m, w_eta_m, index[:-1] + 0.5, save_fig_path,
    #                 title=r'$B_z(T_m,\omega)$', label='Bz_wk_c', flag=False)
    # dispersion_plot(save["ex"], bz_m, eta_m, w_eta_m, save_fig_path, title=r'$E_x(T_m,\omega)$',
    #                         label='Ex_wk', flag=False)
    # dispersion_plot(save["bz"], bz_c, eta, w_eta, save_fig_path, title=r'$B_z(T_m,\omega)$',
    #                         label='Bz_wk', flag=False)
    # dispersion_plot(save["ex"], ez_m, eta_m, w_eta_m, index, save_fig_path, title=r'$E_x(T_m,\omega)$',
    # label='Ex_wk', flag=False)

    theory_plot(xi, w_xi, xi_m, w_xi_m, eta, w_eta, eta_m, w_eta_m, save_fig_path,
                    label='Dis.relation')
"""

def save_phase_speed(vx, vy, vxi, vyi, save_fig_path):

    phase_speed(vx, vy, save_fig_path, title='Electron phase space',
                label='Electron_phase', vmin=None, vmax=None)
    phase_speed(vxi, vyi, save_fig_path, title='Ion phase space',
                label='Ion_phase', vmin=None, vmax=None)

"""
def save_field_plot(save, save_fig_path):

    field_plot(save["ex"], save_fig_path, title=r'$E_r(x,t)$', label='Ex_xt')
    field_plot(save["ey"], save_fig_path, title=r'$E_\theta(x,t)$', label='Ey_xt')
    field_plot(save["ez"], save_fig_path, title=r'$E_z(x,t)$', label='Ez_xt')
    field_plot(save["by"], save_fig_path, title=r'$B_\theta(x,t)$', label='By_xt')
    field_plot(save["bz"], save_fig_path, title=r'$B_z(x,t)$', label='Bz_xt')
"""
def save_field_plot(save, save_fig_path,
                    r_fixed=None, th_fixed=0.0,
                    dt_save=dt):

    # ===============================
    # Spatial grids
    # ===============================
    r = np.linspace(xmin, xmax, nx + 1)
    rh = 0.5 * (r[:-1] + r[1:])

    ny = save["ez"].shape[2]
    dy = 2.0 * np.pi / ny

    th = np.arange(ny) * dy
    thh = th + 0.5 * dy

    if r_fixed is None:
        r_fixed = 0.5 * (xmin + xmax)

    os.makedirs(save_fig_path, exist_ok=True)

    # ===============================
    # Field components
    # ===============================
    fields = {
        "ex": (save["ex"][:, 1:-1, :],
               rh, th, r'$E_r$'),

        "ey": (save["ey"],
               r, thh, r'$E_\theta$'),

        "ez": (save["ez"],
               r, th, r'$E_z$'),

        "bx": (save["bx"],
               r, thh, r'$B_r$'),

        "by": (save["by"][:, 1:-1, :],
               rh, th, r'$B_\theta$'),

        "bz": (save["bz"][:, 1:-1, :],
               rh, thh, r'$B_z$')
    }

    for key, (f, rg, tg, title) in fields.items():

        # ===============================
        # Radial-time evolution
        # ===============================
        delta_th = (
            tg - th_fixed + np.pi
        ) % (2.0 * np.pi) - np.pi

        k = np.argmin(np.abs(delta_th))

        field_plot(
            f[:, :, k],
            rg,
            save_fig_path,
            title=title + rf' ($\theta={tg[k]:.3f}$)',
            label=f'{key}_rt',
            xlabel=r'$r\omega_{pe}/c$',
            xlim=(xmin, xmax),
            dt_save=dt_save
        )

        # ===============================
        # Azimuthal-time evolution
        # ===============================
        j = np.argmin(np.abs(rg - r_fixed))

        # Periodic extension
        tg_plot = np.concatenate((
            [tg[-1] - 2.0*np.pi],
            tg,
            [tg[0] + 2.0*np.pi]
        ))

        f_plot = np.concatenate((
            f[:, j, -1:],
            f[:, j, :],
            f[:, j, :1]
        ), axis=1)

        field_plot(
            f_plot,
            tg_plot,
            save_fig_path,
            title=title + rf' ($r={rg[j]:.3f}$)',
            label=f'{key}_tht',
            xlabel=r'$\theta$',
            xlim=(0, 2.0*np.pi),
            dt_save=dt_save
        )



def field_plot(field, grid, save_path,
               title, label, xlabel,
               xlim=None, dt_save=dt):

    nt = field.shape[0]
    t = np.arange(nt) * dt_save

    vmax = max(np.max(np.abs(field)), 1.0e-15)

    fig, ax = plt.subplots(figsize=(8, 6))

    pcm = ax.pcolormesh(
        grid, t, field,
        shading='auto',
        cmap='RdBu_r',
        vmin=-vmax,
        vmax=vmax
    )

    ax.set_xlabel(xlabel, fontsize=fontsize)
    ax.set_ylabel(r'$t\omega_{pe}$', fontsize=fontsize)
    ax.set_title(title, fontsize=fontsize)

    if xlim is not None:
        ax.set_xlim(xlim)

    if xlabel == r'$\theta$':

        ax.set_xticks([
            0, np.pi/2, np.pi,
            3*np.pi/2, 2*np.pi
        ])

        ax.set_xticklabels([
            r'$0$', r'$\pi/2$', r'$\pi$',
            r'$3\pi/2$', r'$2\pi$'
        ])

    ax.tick_params(labelsize=fontsize - 2)

    cbar = fig.colorbar(pcm, ax=ax)
    cbar.ax.tick_params(labelsize=fontsize - 4)

    fig.tight_layout()

    fig.savefig(
        os.path.join(save_path, f'{label}.png'),
        dpi=300,
        bbox_inches='tight'
    )

    plt.close(fig)


def plot_mode(r_grid, f, label):

    ny = f.shape[1]

    # Fourier transform
    f_m = np.fft.fft(f, axis=1) / ny

    # Mode numbers
    modes = np.fft.fftfreq(ny, d=1.0 / ny)

    modes_plot = np.fft.fftshift(modes)

    # Mode amplitude
    amp = np.fft.fftshift(
        np.abs(f_m), axes=1
    )

    # Plot
    plt.figure(figsize=(9, 6))

    plt.pcolormesh(
        r_grid, modes_plot, amp.T,
        cmap="viridis",
        shading="auto"
    )

    cbar = plt.colorbar()
    cbar.set_label(label, fontsize=20)
    cbar.ax.tick_params(labelsize=15)

    plt.xlabel(r"$r$", fontsize=20)
    plt.ylabel(r"$m$", fontsize=20)

    plt.ylim(-10, 10)
    plt.tick_params(labelsize=15)

    plt.tight_layout()
    plt.show()


def plot_mesh(xmin, xmax, nx, ny, dy):

    r = np.linspace(xmin, xmax, nx + 1)
    th = np.arange(ny + 1) * dy
    R, TH = np.meshgrid(r, th, indexing="ij")
    X = R * np.cos(TH)
    Y = R * np.sin(TH)

    plt.figure(figsize=(8, 8))
    # Radial grid lines
    plt.plot(X, Y, color="black", linewidth=0.3)

    # Azimuthal grid lines
    plt.plot(X.T, Y.T, color="black", linewidth=0.3)

    plt.xlabel(r"$x$", fontsize=20)
    plt.ylabel(r"$y$", fontsize=20)
    plt.tick_params(labelsize=15)

    plt.axis("equal")
    plt.tight_layout()
    plt.show()


def plot_cfl():
    ratio = np.linspace(1, 10, 200)
    y = 1/(np.sqrt(1 + ratio**2))
    plt.figure(figsize=(9, 6))
    plt.plot(ratio, y, "b-", linewidth=2)
    plt.xlabel(r"$R_{max} / R_{min}$", fontsize=20)
    plt.ylabel(r"$\Delta t / \lambda_{De}$", fontsize=20)
    plt.xlim(1, 10)
    plt.tick_params(labelsize=15)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


import numpy as np


def numerical_diagnostics(
    xmin, xmax, nx, ny, dt, nt,
    wpe, wce0, vth, nptcl,
    mass_ratio, temp_ratio,
    nptcl_i=None, Z=1, cfl_safety=0.5):

    # =====================================
    # Basic parameters
    # =====================================

    Lr = xmax - xmin
    Tsim = nt * dt

    dx = Lr / nx
    dy = 2.0 * np.pi / ny

    dl_th_min = xmin * dy
    dl_th_max = xmax * dy

    area = np.pi * (xmax**2 - xmin**2)
    ncells = nx * ny

    r_half_min = xmin + 0.5 * dx
    r_half_max = xmax - 0.5 * dx

    if nptcl_i is None:
        nptcl_i = nptcl

    def check(value, limit):
        return "PASS" if value <= limit + 1e-12 else "WARNING"

    # =====================================
    # Ion parameters
    # =====================================

    wpi = wpe * np.sqrt(Z / mass_ratio)

    wci0 = -Z * wce0 / mass_ratio

    vthi = vth * np.sqrt(temp_ratio / mass_ratio)

    # =====================================
    # Debye lengths
    # =====================================

    lambda_De = vth / wpe
    lambda_Di = vthi / wpi

    lambda_D = 1.0 / np.sqrt(1.0 / lambda_De**2 + 1.0 / lambda_Di**2)

    # =====================================
    # CFL condition
    # =====================================

    dt_CFL = 1.0 / (np.sqrt(1.0 / dx**2 + 1.0 / dl_th_min**2))

    CFL = dt / dt_CFL

    # Recommended time step
    dt_max = min(
        cfl_safety * dt_CFL,
        0.1 / max(wpe, wpi),
        0.1 / max(abs(wce0), abs(wci0))
        if wce0 != 0.0 else np.inf
    )

    # =====================================
    # General diagnostics
    # =====================================

    print("=" * 70)
    print("                 NUMERICAL DIAGNOSTICS")
    print("=" * 70)

    print("\n[1] Computational domain")
    print("-" * 70)

    print(f"xmin                 = {xmin:.6e}")
    print(f"xmax                 = {xmax:.6e}")
    print(f"Lr                   = {Lr:.6e}")
    print(f"nx                   = {nx}")
    print(f"ny                   = {ny}")
    print(f"dr                   = {dx:.6e}")
    print(f"dtheta               = {dy:.6e}")
    print(f"rmin*dtheta          = {dl_th_min:.6e}")
    print(f"rmax*dtheta          = {dl_th_max:.6e}")
    print(f"Total cells          = {ncells:,}")
    print(f"Domain area          = {area:.6e}")

    print("\n[2] Temporal grid and CFL")
    print("-" * 70)

    print(f"dt                   = {dt:.6e}")
    print(f"nt                   = {nt}")
    print(f"Simulation time      = {Tsim:.6e}")
    print(f"dt_CFL               = {dt_CFL:.6e}")
    print(f"CFL number           = {CFL:.6e}"
          f" [{check(CFL, 1.0)}]")
    print(f"CFL safety check     = {check(CFL, cfl_safety)}")
    print(f"Recommended max dt   = {dt_max:.6e}")

    print("\n[3] Plasma parameters")
    print("-" * 70)

    print(f"mi/me                = {mass_ratio:.6e}")
    print(f"Ti/Te                = {temp_ratio:.6e}")
    print(f"Z                    = {Z}")
    print(f"Electron Debye length= {lambda_De:.6e}")
    print(f"Ion Debye length     = {lambda_Di:.6e}")
    print(f"Total Debye length   = {lambda_D:.6e}")

    # =====================================
    # Species parameters
    # =====================================

    species = {
        "Electron": {
            "wp": wpe,
            "wc": wce0,
            "vth": vth,
            "Np": nptcl
        },

        "Ion": {
            "wp": wpi,
            "wc": wci0,
            "vth": vthi,
            "Np": nptcl_i
        }
    }

    # =====================================
    # Species diagnostics
    # =====================================

    for name, params in species.items():

        wp = params["wp"]
        wc = params["wc"]
        vt = params["vth"]
        Np = params["Np"]

        lambda_Ds = vt / wp
        ds = 1.0 / wp
        Tp = 2.0 * np.pi / wp

        # Particle statistics

        n_sim = Np / area

        ppc = Np / ncells

        ppc_min = (n_sim * r_half_min * dx * dy)

        ppc_max = (n_sim * r_half_max * dx * dy)

        ND = n_sim * lambda_Ds**2

        # =================================
        # Basic species parameters
        # =================================

        print("\n" + "=" * 70)
        print(f"                    {name.upper()}")
        print("=" * 70)

        print("\nPhysical parameters")
        print("-" * 70)

        print(f"Plasma frequency     = {wp:.6e}")
        print(f"Cyclotron frequency  = {wc:.6e}")
        print(f"Thermal velocity     = {vt:.6e}")
        print(f"Debye length         = {lambda_Ds:.6e}")
        print(f"Inertial length      = {ds:.6e}")

        # =================================
        # Spatial resolution
        # =================================

        print("\nSpatial resolution")
        print("-" * 70)

        print(f"dr / lambda_D        = {dx/lambda_Ds:.6e}")
        print(f"rmin*dth / lambda_D  = {dl_th_min/lambda_Ds:.6e}")
        print(f"rmax*dth / lambda_D  = {dl_th_max/lambda_Ds:.6e}")

        print(f"Lr / lambda_D        = {Lr/lambda_Ds:.6e}")
        print(f"Lr / inertial length = {Lr/ds:.6e}")

        # =================================
        # Temporal resolution
        # =================================

        print("\nTemporal resolution")
        print("-" * 70)

        print(f"wp*dt                = {wp*dt:.6e}"
              f" [{check(wp*dt, 0.1)}]")

        print(f"|wc|*dt              = {abs(wc)*dt:.6e}"
              f" [{check(abs(wc)*dt, 0.1)}]")

        print(f"Plasma period        = {Tp:.6e}")
        print(f"Steps/plasma period  = {Tp/dt:.2f}")
        print(f"Number of periods    = {Tsim/Tp:.6e}")

        # =================================
        # Gyromotion
        # =================================

        print("\nGyromotion diagnostics")
        print("-" * 70)

        if wc != 0.0:

            rL = vt / abs(wc)
            Tc = 2.0 * np.pi / abs(wc)

            print(f"Larmor radius        = {rL:.6e}")
            print(f"Larmor diameter      = {2*rL:.6e}")

            print(f"Lr / rL              = {Lr/rL:.6e}")
            print(f"Lr / (2*rL)          = {Lr/(2*rL):.6e}")

            print(f"dr / rL              = {dx/rL:.6e}")
            print(f"rmin*dth / rL        = {dl_th_min/rL:.6e}")
            print(f"rmax*dth / rL        = {dl_th_max/rL:.6e}")

            print(f"Gyroperiod           = {Tc:.6e}")
            print(f"Steps/gyroperiod     = {Tc/dt:.2f}")
            print(f"Number of gyrations  = {Tsim/Tc:.6e}")

            if Lr < 2*rL:
                print(
                    "WARNING: Domain width is smaller "
                    "than the thermal Larmor diameter."
                )

            if Tsim < Tc:
                print(
                    "WARNING: Simulation time is shorter "
                    "than one gyroperiod."
                )

        else:
            print("Unmagnetized species.")

        # =================================
        # Particle displacement
        # =================================

        print("\nParticle displacement")
        print("-" * 70)

        print(f"vth*dt / dr          = {vt*dt/dx:.6e}")

        print(f"vth*dt / (rmin*dth)  = "
              f"{vt*dt/dl_th_min:.6e}")

        print(f"4vth*dt / dr         = {4*vt*dt/dx:.6e}")

        print(f"4vth*dt / (rmin*dth) = "
              f"{4*vt*dt/dl_th_min:.6e}")

        # =================================
        # Particle statistics
        # =================================

        print("\nParticle statistics")
        print("-" * 70)

        print(f"Total particles      = {Np:,}")
        print(f"Average PPC          = {ppc:.6f}")
        print(f"Minimum expected PPC = {ppc_min:.6f}")
        print(f"Maximum expected PPC = {ppc_max:.6f}")
        print(f"ND (2D)              = {ND:.6f}")

    # =====================================
    # Summary
    # =====================================

    print("\n" + "=" * 70)
    print("                     SUMMARY")
    print("=" * 70)

    print(f"Radial Debye resolution    : "
          f"{check(dx/lambda_De, 1.0)}")

    print(f"Azimuthal Debye resolution : "
          f"{check(dl_th_max/lambda_De, 1.0)}")

    print(f"Electron plasma resolution : "
          f"{check(wpe*dt, 0.1)}")

    print(f"Ion plasma resolution      : "
          f"{check(wpi*dt, 0.1)}")

    print(f"Electron gyro resolution   : "
          f"{check(abs(wce0)*dt, 0.1)}")

    print(f"Ion gyro resolution        : "
          f"{check(abs(wci0)*dt, 0.1)}")

    print(f"CFL condition              : "
          f"{check(CFL, 1.0)}")

    print(f"CFL safety margin          : "
          f"{check(CFL, cfl_safety)}")

    print("=" * 70)