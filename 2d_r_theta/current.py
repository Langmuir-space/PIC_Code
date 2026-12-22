import numpy as np
from params import nx, ny, vjk, vjhk
from move import weighting
from numba import njit


@njit(cache=True, fastmath=False)
def scatter(F, f, weights):

    j0, j1, k0, k1, w00, w10, w01, w11 = weights

    for p in range(f.size):

        F[j0[p], k0[p]] += f[p]*w00[p]
        F[j1[p], k0[p]] += f[p]*w10[p]
        F[j0[p], k1[p]] += f[p]*w01[p]
        F[j1[p], k1[p]] += f[p]*w11[p]

    return F


def deposit(x, y, vx, vy, vz, q):
    jx = np.zeros((nx + 2, ny))     # jx(j+0.5, k)
    jy = np.zeros((nx + 1, ny))     # jy(j, k+0.5)
    jz = np.zeros((nx + 1, ny))     # jz(j, k)
    rho = np.zeros((nx + 1, ny))    # rho(j, k)

    # Grid indices and weights
    w00 = weighting(x, y, 0.0, 0.0)
    w10 = weighting(x, y, 0.5, 0.0)
    w01 = weighting(x, y, 0.0, 0.5)

    # Charge deposition
    rho = scatter(rho, np.full(x.size, q), w00)

    # Current deposition
    jx = scatter(jx, q*vx, w10)
    jy = scatter(jy, q*vy, w01)
    jz = scatter(jz, q*vz, w00)

    # Normalize by grid volume
    V = vjk[:, None]
    Vh = vjhk[:, None]

    return jx/Vh, jy/V, jz/V, rho/V


if __name__ == "__main__":

    from input import x_ini, y_ini, vx0, vy0, vz0, xi_ini, yi_ini, vxi0, vyi0, vzi0
    from params import nptcl, qe, vjk, qi, r, th, xmin, xmax
    import matplotlib.pyplot as plt
    import os

    # Initial charge and current density
    jx_e, jy_e, jz_e, rho_e = deposit(
        x_ini, y_ini, vx0, vy0, vz0, qe
    )

    jx_i, jy_i, jz_i, rho_i = deposit(
        xi_ini, yi_ini, vxi0, vyi0, vzi0, qi
    )

    # Total charge
    Q_particle = nptcl*qe
    Q_grid = np.sum(rho_e*vjk[:, None])
    Qi_particle = nptcl*qi
    Qi_grid = np.sum(rho_i*vjk[:, None])

    # Relative error
    error = np.abs(Q_grid - Q_particle)/np.abs(Q_particle)
    errori = np.abs(Qi_grid - Qi_particle)/np.abs(Qi_particle)

    print(f'Particle charge = {Q_particle:.15e}')
    print(f'Grid charge     = {Q_grid:.15e}')
    print(f'Relative error  = {error:.15e}')
    print(f'Particle charge = {Qi_particle:.15e}')
    print(f'Grid charge     = {Qi_grid:.15e}')
    print(f'Relative error  = {errori:.15e}')

    from params import ny

    V_total = np.sum(vjk)*ny

    rho_ave = np.sum(rho_e*vjk[:, None])/V_total

    print(f'Average charge density = {rho_ave:.15e}')
    ne = -rho_e

    # Periodic boundary for visualization
    th_plot = np.append(th, 2*np.pi)
    ne_plot = np.concatenate([ne, ne[:, :1]], axis=1)

    R, TH = np.meshgrid(r, th_plot, indexing='ij')

    X = R * np.cos(TH)
    Y = R * np.sin(TH)

    fig, ax = plt.subplots(figsize=(8, 8))

    im = ax.pcolormesh(
        X, Y, ne_plot,
        shading='gouraud',
        cmap='jet'
    )

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label(r'$n_e/n_0$', fontsize=25)
    cbar.ax.tick_params(labelsize=20)

    ax.set_xlabel(r'$x\ (\omega_{pe}/c)$', fontsize=25)
    ax.set_ylabel(r'$y\ (\omega_{pe}/c)$', fontsize=25)

    ax.set_aspect('equal')
    ax.tick_params(labelsize=20)

    plt.tight_layout()
    save_path = 'C:/Users/kasik/OneDrive - Kyushu University/myseminar/seminar_20261223'
    plt.savefig(os.path.join(save_path, "fig6.png"), dpi=600, bbox_inches='tight')
    plt.close()

    # Radial density profile
    ne_r = np.mean(ne, axis=1)

    # Azimuthal density profile
    ne_th = np.sum(ne * vjk[:, None], axis=0) / np.sum(vjk)

    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    # ===============================
    # Radial density profile
    # ===============================
    ax[0].plot(r, ne_r, color='blue', lw=3,
            label='PIC')

    ax[0].axhline(1.0, color='black', ls='--', lw=2.5,
                label='Theory')

    ax[0].set_xlabel(r'$r\ (\omega_{pe}/c)$', fontsize=25)
    ax[0].set_ylabel(r'$n_e/n_0$', fontsize=25)
    ax[0].set_xlim(xmin, xmax)

    # ===============================
    # Azimuthal density profile
    # ===============================
    ax[1].plot(th_plot, np.append(ne_th, ne_th[0]),
            color='blue', lw=3, label='PIC')

    ax[1].axhline(1.0, color='black', ls='--', lw=2.5,
                label='Theory')

    ax[1].set_xlabel(r'$\theta$', fontsize=25)
    ax[1].set_ylabel(r'$n_e/n_0$', fontsize=25)
    ax[1].set_xlim(0, 2*np.pi)

    ax[1].set_xticks([0, np.pi, 2*np.pi])
    ax[1].set_xticklabels(['0', r'$\pi$', r'$2\pi$'])

    for a in ax:
        a.set_ylim(0, 2)
        a.tick_params(labelsize=20)
        a.legend(fontsize=18, loc='upper right')

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "fig7.png"), dpi=600, bbox_inches='tight')
    plt.close()

    # ===============================
    # Density profiles and PDFs
    # ===============================
    ne_r = np.mean(ne, axis=1)
    ne_th = np.sum(ne * vjk[:, None], axis=0) / np.sum(vjk)

    r_theory = np.linspace(xmin, xmax, 1000)
    pdf_r = 2*r_theory / (xmax**2 - xmin**2)

    fig, ax = plt.subplots(1, 2, figsize=(16, 6))

    # Secondary y-axes
    ax_pdf = [a.twinx() for a in ax]

    # ===============================
    # Radial distribution
    # ===============================
    # Electron density (left axis)
    ax[0].plot(r, ne_r,
            color='blue', lw=3, label='PIC')

    ax[0].axhline(1.0,
                color='black', ls='--', lw=2.5)

    # PDF (right axis)
    ax_pdf[0].plot(r_theory, pdf_r,
                color='red', lw=2.5, label='PDF')

    ax[0].set_xlabel(r'$r\ (\omega_{pe}/c)$', fontsize=25)
    ax[0].set_xlim(xmin, xmax)

    ax_pdf[0].set_ylim(0, np.max(pdf_r)*1.2)

    # ===============================
    # Azimuthal distribution
    # ===============================
    # Electron density (left axis)
    ax[1].plot(th_plot, np.append(ne_th, ne_th[0]),
            color='blue', lw=3, label='PIC')

    ax[1].axhline(1.0,
                color='black', ls='--', lw=2.5)

    # PDF (right axis)
    ax_pdf[1].axhline(1/(2*np.pi),
                    color='red', lw=2.5, label='PDF')

    ax[1].set_xlabel(r'$\theta$', fontsize=25)
    ax[1].set_xlim(0, 2*np.pi)

    ax[1].set_xticks([0, np.pi, 2*np.pi])
    ax[1].set_xticklabels(['0', r'$\pi$', r'$2\pi$'])

    ax_pdf[1].set_ylim(0, 0.25)

    # ===============================
    # Plot settings
    # ===============================
    for a, b in zip(ax, ax_pdf):

        # Left axis: electron density
        a.set_ylabel(r'$n_e/n_0$', fontsize=25, color='blue')
        a.set_ylim(0, 2)
        a.set_yticks([0, 1, 2])

        a.tick_params(axis='x', labelsize=20)
        a.tick_params(axis='y', labelsize=20, colors='blue')
        a.spines['left'].set_color('blue')

        # Right axis: PDF
        b.set_ylabel('PDF', fontsize=25, color='red')
        b.tick_params(axis='y', labelsize=20, colors='red')
        b.spines['right'].set_color('red')
        b.spines['left'].set_visible(False)

        # Combined legend
        lines1, labels1 = a.get_legend_handles_labels()
        lines2, labels2 = b.get_legend_handles_labels()

        a.legend(lines1 + lines2,
                labels1 + labels2,
                fontsize=18, loc='upper left')

    plt.tight_layout()

    plt.savefig(os.path.join(save_path, "fig8.png"), dpi=600, bbox_inches='tight')

    plt.close()