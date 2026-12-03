import numpy as np
from params import nx, x0
from setrho import vj
from numba import njit


def curnt(x, v, q):

    curnt = np.zeros(nx + 1)
    ij = np.floor(x).astype(np.int64)
    ij1 = ij + 1
    area = 2*ij + 1
    delta = x - ij
    wL = delta*(delta + 2*ij)/area
    wR = 1.0 - wL

    np.add.at(curnt, ij-x0, q*wR*v)
    np.add.at(curnt, ij1-x0, q*wL*v)

    curnt /= vj

    return curnt


@njit(cache=True, fastmath=False)
def deposit(x, vy, vz, q):
    jy = np.zeros(nx + 1)
    jz = np.zeros(nx + 1)
    rho = np.zeros(nx + 1)

    for k in range(x.size):
        ij = int(np.floor(x[k]))
        delta = x[k] - ij

        wL = delta*(delta + 2*ij)/(2*ij + 1)
        wR = 1.0 - wL

        pos = ij - x0

        if pos < 0 or pos + 1 > nx:
            raise IndexError('particle outside deposition grid')

        qL = q*wR
        qR = q*wL

        # Left grid
        jy[pos] += qL*vy[k]
        jz[pos] += qL*vz[k]
        rho[pos] += qL

        # Right grid
        jy[pos+1] += qR*vy[k]
        jz[pos+1] += qR*vz[k]
        rho[pos+1] += qR

    return jy/vj, jz/vj, rho/vj