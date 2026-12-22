import numpy as np
from params import nptcl, vth, vthi, qme, wce0, theta, seed, \
                    xmin, xmax, dx, x0, ny

np.random.seed(seed)
# ====================================
# at t = 0 For Electron
# ====================================
u_e = np.random.rand(nptcl)
x_ini = np.sqrt(xmin**2 + u_e*(xmax**2 - xmin**2))/dx
y_ini = np.random.rand(nptcl)*ny

vx0 = np.random.randn(nptcl)*vth
vy0 = np.random.randn(nptcl)*vth
vz0 = np.random.randn(nptcl)*vth
gamma0 = 1. / np.sqrt(1 - vx0*vx0 - vy0*vy0 - vz0*vz0)
ake0 = np.sum(gamma0 - 1)

# ====================================
# at t = 0 For Ion
# ====================================
u_i = np.random.rand(nptcl)
xi_ini = np.sqrt(xmin**2 + u_i * (xmax**2 - xmin**2))/dx
yi_ini = np.random.rand(nptcl)*ny

vxi0 = np.random.randn(nptcl)*vthi
vyi0 = np.random.randn(nptcl)*vthi
vzi0 = np.random.randn(nptcl)*vthi
gammai0 = 1. / np.sqrt(1 - vxi0*vxi0 - vyi0*vyi0 - vzi0*vzi0)
aki0 = np.sum(gammai0 - 1)

# ====================================
# Background Magneticfield
# ====================================
bx0 = wce0/qme*np.cos(theta/180.*np.pi)
by0 = 0.0
bz0 = wce0/qme*np.sin(theta/180.*np.pi)


if __name__ == '__main__':

    import matplotlib.pyplot as plt
    from params import dy, nx
    import os

    # Cylindrical coordinates
    r_e = x_ini*dx
    th_e = y_ini*dy

    r_i = xi_ini*dx
    th_i = yi_ini*dy

    # Cartesian coordinates
    X_e = r_e*np.cos(th_e)
    Y_e = r_e*np.sin(th_e)

    X_i = r_i*np.cos(th_i)
    Y_i = r_i*np.sin(th_i)

    r_grid = (x0 + np.arange(nx + 1))*dx
    th_grid = np.arange(ny)*dy

    th_plot = np.linspace(0, 2*np.pi, 1000)

    fig, ax = plt.subplots(figsize=(8, 8))

    # Radial grid
    for rj in r_grid:
        ax.plot(rj*np.cos(th_plot), rj*np.sin(th_plot),
                color='black', lw=2.5, alpha=0.5)

    # Azimuthal grid
    for thk in th_grid:
        ax.plot(r_grid*np.cos(thk), r_grid*np.sin(thk),
                color='black', lw=2.5, alpha=0.5)

    # Electron distribution
    ax.scatter(X_e, Y_e, s=1.5, color='blue')

    # Plot settings
    ax.set_xlabel(r'$x\ (\omega_{pe}/c)$', fontsize=25)
    ax.set_ylabel(r'$y\ (\omega_{pe}/c)$', fontsize=25)

    ax.set_aspect('equal')
    ax.set_xlim(-xmax*1.05, xmax*1.05)
    ax.set_ylim(-xmax*1.05, xmax*1.05)

    ax.tick_params(labelsize=20)

    plt.tight_layout()

    # Save figures
    save_path = 'C:/Users/kasik/OneDrive - Kyushu University/myseminar/seminar_20261223'
    plt.savefig(os.path.join(save_path, "fig4.png"), dpi=600, bbox_inches='tight')
    plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    # ===============================
    # Radial distribution (CDF)
    # ===============================
    r_sorted = np.sort(r_e)
    cdf = np.arange(1, len(r_e)+1) / len(r_e)

    r_theory = np.linspace(xmin, xmax, 1000)
    cdf_theory = (r_theory**2 - xmin**2) / (xmax**2 - xmin**2)
    pdf_r = 2*r_theory / (xmax**2 - xmin**2)

    # ax[0].plot(r_sorted, cdf,
    #         color='blue', lw=3, label='PIC')

    ax[0].plot(r_theory, pdf_r,
            color='blue', lw=2.5)

    ax[0].set_xlabel(r'$r\ (\omega_{pe}/c)$', fontsize=25)
    ax[0].set_ylabel('PDF', fontsize=25)

    ax[0].set_xlim(xmin, xmax)
    ax[0].set_ylim(0, None)
    ax[0].set_yticks([0, 0.5, 1])

    # ===============================
    # Azimuthal distribution (PDF)
    # ===============================
    # ax[1].hist(th_e, bins=64,
    #         range=(0, 2*np.pi),
    #         density=True,
    #         color='blue', alpha=0.5,
    #         label='PIC')

    ax[1].axhline(1/(2*np.pi),
                color='blue', lw=2.5)

    ax[1].set_xlabel(r'$\theta$', fontsize=25)
    ax[1].set_ylabel('PDF', fontsize=25)

    ax[1].set_xlim(0, 2*np.pi)
    ax[1].set_ylim(0, 0.25)

    ax[1].set_xticks([0, np.pi, 2*np.pi])
    ax[1].set_xticklabels(['0', r'$\pi$', r'$2\pi$'])

    # ===============================
    # Plot settings
    # ===============================
    for a in ax:
        a.tick_params(labelsize=20)
        # a.legend(fontsize=18, loc='upper left')

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "fig5.png"), dpi=600, bbox_inches='tight')
    plt.close()
