import numpy as np
from params import nx, dx, dy, dt, dtdr, index, r
from poisson import tdma_pre
import matplotlib.pyplot as plt

if index[0] == 0:
    a = np.zeros(nx)
    b = np.zeros(nx)
    c = np.zeros(nx)
    a[0] = 0
    a[1:] = - (1 - 1/(2*index[1:-1]))
    b[0] = 4
    b[1:] = 2
    c[0] = -4
    c[1:] = - (1 + 1/(2*index[1:-1]))
    c[-1] = 0
else:
    a = np.zeros(nx-1)
    b = np.zeros(nx-1)
    c = np.zeros(nx-1)
    a[0] = 0
    a[1:] = - (1 - 1/(2*index[2:-1]))
    b[:] = 2
    c[:-1] = - (1 + 1/(2*index[1:-2]))
    c[-1] = 0

bp, cp = tdma_pre(a, b, c)


def field_energy(ex, ey, ez, by, bz):
    return np.sum(ex**2), np.sum(ey**2), np.sum(ez**2), \
        np.sum(by**2), np.sum(bz**2)


def first_b(by, bz, ey, ez):
    by[1:-1] += 0.5*dtdr*(ez[1:] - ez[:-1])
    by[0] = (index[0] - 0.5)/(index[0] + 0.5)*by[1]
    by[-1] = (index[-1] + 0.5)/(index[-1] - 0.5)*by[-2]
    bz[1:-1] += - 0.5*dtdr*(index[1:]*ey[1:] - index[:-1]*ey[:-1])/(index[:-1] + 0.5)
    bz[0] = bz[1]; bz[-1] = bz[-2]
    return by, bz


def ftdt(ey, ez, by, bz, jy, jz):

    ey[1:-1] += - dtdr*(bz[2:-1] - bz[1:-2]) - dt*jy[1:-1]
    ez[1:-1] += dtdr*((index[1:-1] + 0.5)*by[2:-1] - (index[1:-1] - 0.5)*by[1:-2])/index[1:-1] - dt*jz[1:-1]
    ey[0] = 0; ey[-1] = 0
    ez[-1] = 0; ez[0] = 0

    by[1:-1] += dtdr*(ez[1:] - ez[:-1])
    by[0] = (index[0] - 0.5)/(index[0] + 0.5)*by[1]
    by[-1] = (index[-1] + 0.5)/(index[-1] - 0.5)*by[-2]
    bz[1:-1] += - dtdr*(index[1:]*ey[1:] - index[:-1]*ey[:-1])/(index[:-1] + 0.5)
    bz[0] = bz[1]; bz[-1] = bz[-2]

    return ey, ez, by, bz


def ftdt_ex(ex, jx):
    ex += - dt*jx
    ex[0] = 0; ex[-1] = 0
    return ex


def convert(byh, bzh):
    by = np.zeros(nx + 1)
    bz = np.zeros(nx + 1)
    by[1:-1] = ((index[1:-1] + 0.5)*byh[1:] + (index[1:-1] - 0.5)*byh[:-1])/(2*index[1:-1])
    bz[1:-1] = (bzh[1:] + bzh[:-1])/2
    by[0] = (index[0] - 0.5)/(index[0] + 0.5)*by[1]
    by[-1] = (index[0] + 0.5)/(index[0] - 0.5)*by[-2]
    bz[0] = bz[1]; bz[-1] = bz[-2]
    # by[0] = (1 + 2*dtdr)*by[0] - 2*dtdr*by[1]
    # by[-1] = (1 - 2*dtdr)*by[-1] + 2*dtdr*by[-2]
    # bz[0] = (1 + 2*dtdr)*bz[0] - 2*dtdr*bz[1]
    # bz[-1] = (1 - 2*dtdr)*bz[-1] + 2*dtdr*bz[-2]
    return by, bz


def efield_bc(ex, ey):

    # ===============================
    # Tangential electric fields
    # ===============================
    ey[0, :] = 0.0
    ey[-1, :] = 0.0

    # ===============================
    # Radial electric field
    # Ghost grids
    # ===============================
    ex[0, :] = ex[1, :]
    ex[-1, :] = ex[-2, :]

    return ex, ey


def electric_field(phi):
    # ===============================
    # phi(nx+1, ny), Ex(nx+2, ny), Ey(nx+1, ny)
    # ===============================
    # Radial electric field
    ex = np.zeros((nx+2, ny))
    ex[1:-1, :] = -(phi[1:, :] - phi[:-1, :])/dx

    # Azimuthal electric field
    ey = -(np.roll(phi, -1, axis=1) - phi) / (r[:, None] * dy)

    # boundary conditions
    ex, ey = efield_bc(ex, ey)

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
    ex, ey = electric_field(phi)

    ex_max_error = np.max(np.abs(ex[1:-1, :] - ex_exact))
    ey_max_error = np.max(np.abs(ey - ey_exact))

    print(f"Er max error     = {ex_max_error:.6e}")
    print(f"Etheta max error = {ey_max_error:.6e}")
    print('pha.shape =', phi.shape)
    print('ex.shape =', ex.shape)
    print('ey.shape =', ey.shape)

    # plot_field(r, th, phi_exact, phi, label=r"$\phi$")
    # plot_field(r_half, th, ex_exact, ex, label=r"$E_r$")
    # plot_field(r, th_half, ey_exact, ey, label=r"$E_\theta$")
    # plot_mode(r, phi, label=r"$|C_m^\phi|$")
    # plot_mode(r_half, ex, label=r"$|C_m^{E_r}|$")
    # plot_mode(r, ey, label=r"$|C_m^{E_\theta}|$")