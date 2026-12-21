import numpy as np
from numba import njit
from params import x0, dtdr, nx, ny, dy


def weighting(x, y, dr_shift, dth_shift):

    # ===============================
    # Radial weighting (SSC)
    # ===============================
    ij = np.floor(x - dr_shift).astype(np.int64)    # ij.shape = (nptcl,)

    # Radial index
    if dr_shift == 0.0:
        ij = np.minimum(ij, x0 + nx - 1)
        j0 = ij - x0

    else:
        j0 = ij - x0 + 1

    j1 = j0 + 1

    rL = ij + dr_shift                              # rL.shape = (nptcl,)
    delta = x - rL

    sr = delta*(delta + 2*rL)/(2*rL + 1)            # sr.shape = (nptcl,)

    # ===============================
    # Azimuthal weighting
    # ===============================
    ik = np.floor(y - dth_shift).astype(np.int64)   # ik.shape = (nptcl,)

    st = y - (ik + dth_shift)                       # st.shape = (nptcl,)

    k0 = ik % ny
    k1 = (ik + 1) % ny

    # ===============================
    # 2D weighting
    # ===============================
    w00 = (1.0 - sr)*(1.0 - st)                     # w00.shape = (nptcl,)
    w10 = sr*(1.0 - st)
    w01 = (1.0 - sr)*st
    w11 = sr*st

    return j0, j1, k0, k1, w00, w10, w01, w11


def interpolate(field, weights):

    j0, j1, k0, k1, w00, w10, w01, w11 = weights    # weights.shape = (8, nptcl)

    field_pt = (
          w00*field[j0, k0]                         # field_pt.shape = (nptcl,)
        + w10*field[j1, k0]
        + w01*field[j0, k1]
        + w11*field[j1, k1]
    )

    return field_pt



def move(vx0, vy0, vz0, gamma0, ae, tx, tz, x, y,
         ex, ey, ez, bx, by, bz):

    # ===============================
    # Weighting for Yee grids
    # ===============================
    w00 = weighting(x, y, 0.0, 0.0)                 # w00.shape = (8, nptcl)
    w10 = weighting(x, y, 0.5, 0.0)
    w01 = weighting(x, y, 0.0, 0.5)
    w11 = weighting(x, y, 0.5, 0.5)

    # ===============================
    # Electric field at particles
    # ===============================
    aexpt = ae*interpolate(ex, w10)                 # aexpt.shape = (nptcl,)
    aeypt = ae*interpolate(ey, w01)
    aezpt = ae*interpolate(ez, w00)

    # ===============================
    # Magnetic field at particles
    # ===============================
    abxpt = ae*interpolate(bx, w01) + tx
    abypt = ae*interpolate(by, w10)
    abzpt = ae*interpolate(bz, w11) + tz

    # ===============================
    # First half electric acceleration
    # ===============================
    gvxs = vx0*gamma0 + aexpt
    gvys = vy0*gamma0 + aeypt
    gvzs = vz0*gamma0 + aezpt

    gamma = np.sqrt(1. + gvxs*gvxs + gvys*gvys + gvzs*gvzs)
    ake = np.sum(gamma - 1)

    # ===============================
    # Magnetic rotation
    # ===============================
    dcg = 1. / gamma
    abxpt = dcg*abxpt
    abypt = dcg*abypt
    abzpt = dcg*abzpt

    vvx = gvxs + gvys*abzpt - gvzs*abypt
    vvy = gvys + gvzs*abxpt - gvxs*abzpt
    vvz = gvzs + gvxs*abypt - gvys*abxpt

    f = 2./(1. + abxpt*abxpt + abypt*abypt + abzpt*abzpt)
    abxpt = f*abxpt
    abypt = f*abypt
    abzpt = f*abzpt

    # ===============================
    # Second half electric acceleration
    # ===============================
    gvxs = gvxs + vvy*abzpt - vvz*abypt + aexpt
    gvys = gvys + vvz*abxpt - vvx*abzpt + aeypt
    gvzs = gvzs + vvx*abypt - vvy*abxpt + aezpt

    gamma = np.sqrt(1. + gvxs*gvxs + gvys*gvys + gvzs*gvzs)
    vx = gvxs / gamma
    vy = gvys / gamma
    vz = gvzs / gamma

    return vx, vy, vz, gamma, ake


@njit(cache=True, fastmath=False)
def push(x, y, vx, vy):

    # ===============================
    # Particle displacement
    # ===============================
    x2 = x + vx*dtdr
    y2 = vy*dtdr

    # ===============================
    # Update cylindrical position
    # ===============================
    r2 = np.sqrt(x2**2 + y2**2)
    alpha = np.arctan2(y2, x2)
    x_new = r2
    y_new = (y + alpha/dy) % ny
    vx_new = np.cos(alpha)*vx + np.sin(alpha)*vy
    vy_new = -np.sin(alpha)*vx + np.cos(alpha)*vy

    return x_new, y_new, vx_new, vy_new


def ptcle_bc(x, y, vx):

    mask_in = (x < x0) | ((x == x0) & (vx < 0))
    x[mask_in] = 2*x0 - x[mask_in]
    vx[mask_in] = - vx[mask_in]

    mask_out = (x > x0 + nx) | ((x == x0 + nx) & (vx > 0))
    x[mask_out] = 2*(nx + x0) - x[mask_out]
    vx[mask_out] = - vx[mask_out]

    y = np.mod(y, ny)

    return x, y, vx
