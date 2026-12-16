import numpy as np
from params import nx, x0, vj, r, th, dx, dy, ny, xmin, xmax, R, TH
from numba import njit
import matplotlib.pyplot as plt


def setrho(x, q):

    rho = np.zeros(nx + 1)
    ij = np.floor(x).astype(np.int64)
    ij1 = ij + 1
    area = 2*ij + 1
    delta = x - ij
    wL = delta*(delta + 2*ij)/area
    wR = 1.0 - wL

    np.add.at(rho, ij-x0, q*wR)
    np.add.at(rho, ij1-x0, q*wL)

    rho /= vj

    return rho


def tdma_pre(a, b, c):
    n = len(b)
    cp = np.zeros(n)
    u = np.zeros(n)

    u[0] = b[0]
    cp[0] = c[0] / u[0]

    for i in range(1, n):
        u[i] = b[i] - a[i] * cp[i - 1]
        if i < n - 1:
            cp[i] = c[i] / u[i]
        else:
            cp[i] = 0.0

    return u, cp


@njit(cache=True, fastmath=False)
def tdma_solve(a, u, cp, d):

    n = len(d)
    x = np.zeros_like(d)

    # Forward substitution
    x[0] = d[0]

    for i in range(1, n):
        x[i] = d[i] - a[i] * x[i - 1] / u[i - 1]

    # Backward substitution
    x[-1] = x[-1]/u[-1]

    for i in range(n - 2, -1, -1):
        x[i] = x[i]/u[i] - cp[i] * x[i + 1]

    return x


def poisson_pre(spectral=False):

    # Interior radial grid
    r_in = r[1:-1]
    nr_in = len(r_in)

    # Azimuthal mode numbers
    modes = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)

    # Lower and upper diagonal
    a = -(1.0 - dx / (2.0 * r_in))
    c = -(1.0 + dx / (2.0 * r_in))

    # Dirichlet boundary conditions
    a[0] = 0.0
    c[-1] = 0.0

    # Allocate arrays
    u_m = np.zeros((ny, nr_in))
    cp_m = np.zeros((ny, nr_in))

    # LU decomposition for each mode
    for l, m in enumerate(modes):

        if spectral:
            Km = m
        else:
            Km = 2.0 * np.sin(m * dy / 2.0) / dy

        # Main diagonal
        b = 2.0 + Km**2 * dx**2 / r_in**2

        # TDMA precalculation
        u_m[l, :], cp_m[l, :] = tdma_pre(a, b, c)

    return a, u_m, cp_m, modes


def poisson_solve(rho, a, u_m, cp_m):

    nr, ny = rho.shape

    # Fourier transform in theta
    rho_m = np.fft.fft(rho, axis=1)

    # Potential in Fourier space
    phi_m = np.zeros_like(rho_m)

    # Solve each azimuthal mode
    for l in range(ny):

        # Right-hand side
        d = rho_m[1:-1, l] * dx**2

        # TDMA
        phi_m[1:-1, l] = tdma_solve(a, u_m[l, :], cp_m[l, :], d)

    # Dirichlet boundary conditions
    phi_m[0, :] = 0.0
    phi_m[-1, :] = 0.0

    # Inverse Fourier transform
    phi = np.fft.ifft(phi_m, axis=1).real

    return phi

