import numpy as np
from params import nx, x0, dx
from numba import njit

index = np.arange(x0, x0+nx+1, 1)
vj = 2*np.pi*index*dx**2
if index[0] == 0:
    vj[0] = 0.25*np.pi*dx**2


def setrho(x, q):

    rhoj = np.zeros(nx + 1)
    ij = np.floor(x).astype(np.int64)
    ij1 = ij + 1
    area = 2*ij + 1
    delta = x - ij
    wL = delta*(delta + 2*ij)/area
    wR = 1.0 - wL

    np.add.at(rhoj, ij-x0, q*wR)
    np.add.at(rhoj, ij1-x0, q*wL)

    rhoj /= vj

    return rhoj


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

    x[0] = d[0]
    for i in range(1, n):
        x[i] = d[i] - a[i] * x[i - 1] / u[i - 1]

    x[-1] = x[-1]/u[-1]
    for i in range(n - 2, -1, -1):
        x[i] = x[i]/u[i] - cp[i] * x[i + 1]

    return x

nx = 2**3
ny = 2**3
dx = 0.1
dy = 0.1

modes = np.fft.fftfreq(ny, d=1.0/ny)

u_m = np.zeros((nx, ny))
cp_m = np.zeros((nx, ny))

for l, m in enumerate(modes):

    Km = 2.0 * np.sin(m*dy/2.0) / dy

    b = 2.0 + Km**2 * dx**2 / x**2

    u_m[:, l], cp_m[:, l] = tdma_pre(a, b, c)