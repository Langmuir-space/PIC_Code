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

    fig, ax = plt.subplots(1, 2, figsize=(14, 7))

    for a in ax:

        # Radial grid
        for rj in r_grid:
            a.plot(rj*np.cos(th_plot), rj*np.sin(th_plot),
                color='gray', lw=0.5, alpha=0.5)

        # Azimuthal grid
        for thk in th_grid:
            a.plot(r_grid*np.cos(thk), r_grid*np.sin(thk),
                color='gray', lw=0.5, alpha=0.5)

        a.set_xlabel(r'$x$', fontsize=20)
        a.set_ylabel(r'$y$', fontsize=20)

        a.set_aspect('equal')
        a.set_xlim(-xmax*1.05, xmax*1.05)
        a.set_ylim(-xmax*1.05, xmax*1.05)

        a.tick_params(labelsize=15)

    # Electron
    ax[0].scatter(X_e, Y_e, s=0.2, color='blue')
    ax[0].set_title('Electron', fontsize=25)

    # Ion
    ax[1].scatter(X_i, Y_i, s=0.2, color='red')
    ax[1].set_title('Ion', fontsize=25)

    plt.tight_layout()
    plt.show()
