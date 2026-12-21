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
    from params import nptcl, qe, vjk, qi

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