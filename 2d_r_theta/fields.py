import numpy as np
from params import nx, ny, dx, dy, dt, x0, r, rh
from poisson import poisson_pre, poisson_solve
import matplotlib.pyplot as plt


def field_energy(ex, ey, ez, by, bz):
    return np.sum(ex**2), np.sum(ey**2), np.sum(ez**2), \
        np.sum(by**2), np.sum(bz**2)


def efield_bc_te(ex, ey, rho):

    ey[0, :] = 0.0
    ey[-1, :] = 0.0

    ex[0, :] = (rh[1]*ex[1, :] - r[0]*dx*rho[0, :])/rh[0]
    ex[-1, :] = (rh[-2]*ex[-2, :] + r[-1]*dx*rho[-1, :])/rh[-1]

    return ex, ey


def efield_bc_tm(ez):

    ez[0, :] = 0.0
    ez[-1, :] = 0.0

    return ez


def bfield_bc_te(bz, jy):

    bz[0, :] = bz[1, :] + dx*jy[0, :]
    bz[-1, :] = bz[-2, :] - dx*jy[-1, :]

    return bz


def bfield_bc_tm(bx, by, jz):

    bx[0, :] = 0
    bx[-1, :] = 0

    by[0, :] = (rh[1]*by[1, :] - r[0]*dx*jz[0, :])/rh[0]
    by[-1, :] = (rh[-2]*by[-2, :] + r[-1]*dx*jz[-1, :])/rh[-1]

    return bx, by


def es_field(rho):
    # ===============================
    # phi(nx+1, ny), Ex(nx+2, ny), Ey(nx+1, ny)
    # ===============================
    # Radial electric field
    ex = np.zeros((nx + 2, ny))
    a, u_m, cp_m, modes = poisson_pre(spectral=False)
    phi = poisson_solve(rho, a, u_m, cp_m)
    ex[1:-1, :] = -(phi[1:, :] - phi[:-1, :])/dx

    # Azimuthal electric field
    ey = -(np.roll(phi, -1, axis=1) - phi) / (r[:, None] * dy)

    # boundary conditions
    ex, ey = efield_bc_te(ex, ey, rho)

    return ex, ey


def first_b(ex, ey, ez, bx, by, bz, jy, jz):

    dt2 = 0.5*dt
    bx += - dt2*(np.roll(ez, -1, axis=1) - ez)/(r[:, None]*dy)
    by[1:-1, :] += dt2*(ez[1:, :] - ez[:-1, :])/dx
    bz[1:-1, :] += - dt2*(r[1:, None]*ey[1:, :] - r[:-1, None]*ey[:-1, :])/(rh[1:-1, None]*dx) \
        + dt2*(np.roll(ex[1:-1, :], -1, axis=1) - ex[1:-1, :])/(rh[1:-1, None]*dy)

    # bondary conditions
    bx, by = bfield_bc_tm(bx, by, jz)
    bz = bfield_bc_te(bz, jy)

    return bx, by, bz


def fdtd_te(ex, ey, bz, jx, jy, rho):
    # ex (nx+2, ny), ey (nx+1, ny), bz (nx+2, ny)
    # jx (nx+2, ny), jy (nx+1, ny)

    ex[1:-1, :] += dt*(bz[1:-1, :] - np.roll(bz[1:-1, :], 1, axis=1))/(rh[1:-1, None]*dy) \
        - dt*jx[1:-1, :]
    ey[1:-1, :] += - dt*(bz[2:-1, :] - bz[1:-2, :])/dx - dt*jy[1:-1, :]

    # boundary conditions
    ex, ey = efield_bc_te(ex, ey, rho)

    bz[1:-1, :] += - dt*(r[1:, None]*ey[1:, :] - r[:-1, None]*ey[:-1, :])/(rh[1:-1, None]*dx) \
        + dt*(np.roll(ex[1:-1, :], -1, axis=1) - ex[1:-1, :])/(rh[1:-1, None]*dy)

    # boundary conditions
    bz = bfield_bc_te(bz, jy)

    return ex, ey, bz


def fdtd_tm(ez, bx, by, jz):
    # ez (nx+1, ny), bx (nx+1, ny), by (nx+2, ny)
    # jz (nx+1, ny)

    ez[1:-1, :] += dt*(rh[2:-1, None]*by[2:-1, :] - rh[1:-2, None]*by[1:-2, :])/(r[1:-1, None]*dx) \
        - dt*(bx[1:-1, :] - np.roll(bx[1:-1, :], 1, axis=1))/(r[1:-1, None]*dy) - dt*jz[1:-1, :]

    # boundary conditions
    ez = efield_bc_tm(ez)

    bx += - dt*(np.roll(ez, -1, axis=1) - ez)/(r[:, None]*dy)
    by[1:-1, :] += dt*(ez[1:, :] - ez[:-1, :])/dx

    # bondary conditions
    bx, by = bfield_bc_tm(bx, by, jz)

    return ez, bx, by


def divergence_e(ex, ey):
    # div_ex, div_ey: (nx+1, ny), (j,k)
    div_ex = (rh[1:, None] * ex[1:, :] - rh[:-1, None] * ex[:-1, :])/(r[:, None]*dx)
    div_ey = (ey - np.roll(ey, 1, axis=1))/(r[:, None]*dy)

    return div_ex + div_ey


def poisson_corrector(ex, ey, rho):

    div_e = divergence_e(ex, ey)
    rho_corr = rho - div_e

    # Solve correction potential
    dex, dey = es_field(rho_corr)

    # Correct electric fields
    ex += dex
    ey += dey

    return ex, ey


    
if __name__ == "__main__":
    from poisson import poisson_solve, poisson_pre
    from params import r, dx, dy, dt, th, dtdr, index, xmin, xmax, nx, ny, R, TH
    from viz import plot_field, plot_mode
    # ===============================
    # Analytical Solution Test
    # ===============================

    A = 1.0
    m = 2

    F = (R - xmin) * (xmax - R)
    G = np.cos(m * TH) + np.sin(m * TH)

    # Given Charge density
    rho = A * (4.0 - (xmin + xmax) / R + m**2 * F / R**2) * G

    # Analytical potential
    phi_exact = A * F * G
    phi_exact_m = np.fft.fft(phi_exact, axis=1) / ny

    # Analytical electric field
    r_half = 0.5 * (r[1:] + r[:-1])
    th_half = th + 0.5 * dy
    R_ex, TH_ex = np.meshgrid(r_half, th, indexing="ij")
    R_ey, TH_ey = np.meshgrid(r, th_half, indexing="ij")

    ex_exact = -A * (xmin + xmax - 2.0 * R_ex) * (np.cos(m * TH_ex) + np.sin(m * TH_ex))
    ey_exact = A * m / R_ey * ((R_ey - xmin) * (xmax - R_ey)) * (np.sin(m * TH_ey) - np.cos(m * TH_ey))

    # ===============================
    # Numerical Solution
    # ===============================

    # Precalculation
    a, u_m, cp_m, modes = poisson_pre(spectral=False)

    # Poisson solver
    phi = poisson_solve(rho, a, u_m, cp_m)
    phi_m = np.fft.fft(phi, axis=1) / ny
    modes_plot = np.fft.fftshift(modes)
    amp = np.fft.fftshift(np.abs(phi_m), axes=1)
    ex, ey = es_field(rho)

    ex_max_error = np.max(np.abs(ex[1:-1, :] - ex_exact))
    ey_max_error = np.max(np.abs(ey - ey_exact))

    # print(f"Er max error     = {ex_max_error:.6e}")
    # print(f"Etheta max error = {ey_max_error:.6e}")
    # print('pha.shape =', phi.shape)
    # print('ex.shape =', ex.shape)
    # print('ey.shape =', ey.shape)
    r = (x0 + np.arange(nx + 1)) * dx
    rh = (x0 + np.arange(nx + 2) - 0.5) * dx

    print('r', r)
    print('rh', rh)


    # plot_field(r, th, phi_exact, phi, label=r"$\phi$")
    # plot_field(r_half, th, ex_exact, ex, label=r"$E_r$")
    # plot_field(r, th_half, ey_exact, ey, label=r"$E_\theta$")
    # plot_mode(r, phi, label=r"$|C_m^\phi|$")
    # plot_mode(r_half, ex, label=r"$|C_m^{E_r}|$")
    # plot_mode(r, ey, label=r"$|C_m^{E_\theta}|$")