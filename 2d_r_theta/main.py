import numpy as np
import os
import time
import matplotlib.pyplot as plt

from params import (nx, ny, nt, qme, qmi, dt, mode,
                    qe, qi, save_path, flag, dx, dy, index)
from move import move, push, ptcle_bc
from fields import (field_energy, es_field, fdtd_te, fdtd_tm, 
                    first_b, poisson_corrector)
from utils import make_dic
from current import deposit
from input import (x_ini, y_ini, vx0, vy0, vz0, xi_ini, yi_ini, vxi0, vyi0, vzi0, 
                   gamma0, gammai0, ake0, aki0, bx0, bz0)


def main():
    # ====================================
    # Load Initial Condition
    # ====================================
    x, y = x_ini.copy(), y_ini.copy()
    vx, vy, vz = vx0.copy(), vy0.copy(), vz0.copy()

    xi, yi = xi_ini.copy(), yi_ini.copy()
    vxi, vyi, vzi = vxi0.copy(), vyi0.copy(), vzi0.copy()

    gamma, gammai = gamma0.copy(), gammai0.copy()
    ake, aki = ake0, aki0

    # ====================================
    # Array Initialization
    # ====================================
    ex = np.zeros((nx + 2, ny))
    ey = np.zeros((nx + 1, ny))
    ez = np.zeros((nx + 1, ny))

    bx = np.zeros((nx + 1, ny))
    by = np.zeros((nx + 2, ny))
    bz = np.zeros((nx + 2, ny))

    jy = np.zeros((nx + 1, ny))
    jz = np.zeros((nx + 1, ny))

    phi = np.zeros((nx + 1, ny))

    # ====================================
    # Electric field at t = 0
    # ====================================
    _, _, _, rhoe = deposit(x, y, vx, vy, vz, qe)
    _, _, _, rhoi = deposit(xi, yi, vxi, vyi, vzi, qi)

    rho = rhoe + rhoi
    ex, ey = es_field(rho)

    # ======================================================
    # Make Save Array at t = nΔt (veloity at t = (n-1/2)Δt)
    # ======================================================
    save = {}
    for name in [
        "ex", "ey", "ez", "bx", "by", "bz", "x", "vx", "vy", "vz",
        "xi", "vxi", "vyi", "vzi", "phi", "ake", "aki",
        "ex2", "ey2", "ez2", "by2", "bz2", "rhoe", "rhoi", "rhoei"]:
        save[name] = []

    # ====================================
    # Velocity at t = -Δt/2
    # ====================================
    ae = 0.5*qme*(- dt/2); tx = ae*bx0; tz = ae*bz0
    vx, vy, vz, gamma, ake = move(
        vx, vy, vz, gamma, ae, tx, tz, x, y, ex, ey, ez, bx, by, bz)

    ai = 0.5*qmi*(- dt/2); txi = ai*bx0; tzi = ai*bz0
    vxi, vyi, vzi, gammai, aki = move(
        vxi, vyi, vzi, gammai, ai, txi, tzi, xi, yi, ex, ey, ez, bx, by, bz)

    ae = 0.5*qme*dt; tx = ae*bx0; tz = ae*bz0
    ai = 0.5*qmi*dt; txi = ai*bx0; tzi = ai*bz0

    # ====================================
    # Magnetic field at t = dt/2
    # ====================================
    if mode == "EM":
        bx_half, by_half, bz_half = \
            first_b(ex, ey, ez, bx.copy(), by.copy(), bz.copy(), jy, jz)

    # ===========================================================
    # Save positions and fields at t = 0 (veloity at t = -Δt/2)
    # ===========================================================
    # save_vars = {"x": x, "xi": xi, "ex": ex, "ey": ey, "ez": ez,
    #              "by": by, "bz": bz, "phi": phi, "vx": vx, "vy": vy,
    #              "vz": vz, "vxi": vxi, "vyi": vyi, "vzi": vzi, "rhoe": rhoe,
    #              "rhoi": rhoi, "rhoei": rho, "ake": ake, "aki": aki,
    #              "ex2": ex2, "ey2": ey2, "ez2": ez2, "by2": by2, "bz2": bz2}
    save_vars = {"ex": ex, "ey": ey, "ez": ez, "bx": bx,
                 "by": by, "bz": bz, "phi": phi, "rhoe": rhoe,
                 "rhoi": rhoi, "rhoei": rho}

    for key, value in save_vars.items():
        save[key].append(value.copy())

    # ====================================
    # Make Save Dictionary
    # ====================================
    if flag:
        save_text_path, save_fig_path = make_dic(save_path)

    # ====================================
    # Time Step Loop
    # ====================================
    t0 = time.time()
    for it in range(0, nt):
        if it == 0:
            print("Calculation Start")

        if it % 10 == 0:
            elapsed = time.time() - t0
            print(f"Step {it}/{nt}  Elapsed: {elapsed:.2f} s")

        # =========================================
        # Velocity at t = (n + 1/2)Δt
        # =========================================
        vx, vy, vz, gamma, ake = move(
            vx, vy, vz, gamma, ae, tx, tz, x, y, ex, ey, ez, bx, by, bz)

        vxi, vyi, vzi, gammai, aki = move(
            vxi, vyi, vzi, gammai, ai, txi, tzi, xi, yi, ex, ey, ez, bx, by, bz)

        # ====================================
        # Save old particle quantities
        # ====================================
        x_old = x.copy(); y_old = y.copy()
        vx_old = vx.copy(); vy_old = vy.copy(); vz_old = vz.copy()

        xi_old = xi.copy(); yi_old = yi.copy()
        vxi_old = vxi.copy(); vyi_old = vyi.copy(); vzi_old = vzi.copy()

        # ====================================
        # Push particles
        # ====================================
        x, y, vx, vy = push(x, y, vx, vy)
        xi, yi, vxi, vyi = push(xi, yi, vxi, vyi)

        # ====================================
        # Particle boundary conditions
        # ====================================
        x, y, vx = ptcle_bc(x, y, vx)
        xi, yi, vxi = ptcle_bc(xi, yi, vxi)

        # ===============================================================
        # Current density at t = (n + 1/2)Δt at x = i
        # ===============================================================
        jxe_old, jye_old, jze_old, _ = deposit(x_old, y_old, vx_old, vy_old, vz_old, qe)
        jxe_new, jye_new, jze_new, rhoe = deposit(x, y, vx, vy, vz, qe)
        jxi_old, jyi_old, jzi_old, _ = deposit(xi_old, yi_old, vxi_old, vyi_old, vzi_old, qi)
        jxi_new, jyi_new, jzi_new, rhoi = deposit(xi, yi, vxi, vyi, vzi, qi)
        jx = 0.5*(jxe_old + jxi_old + jxe_new + jxi_new)
        jy = 0.5*(jye_old + jyi_old + jye_new + jyi_new)
        jz = 0.5*(jze_old + jzi_old + jze_new + jzi_new)

        # ====================================
        # Charge density at t = (n + 1)Δt
        # ====================================
        rho = rhoe + rhoi

        # ======================================
        # Field at t = (n + 1)Δt at x = i
        # ======================================
        if mode == 'ES':
            ex, ey = es_field(rho)

        elif mode == "EM":
            bx_old, by_old, bz_old = bx_half.copy(), by_half.copy(), bz_half.copy()
            ex, ey, bz_half = fdtd_te(ex, ey, bz_half, jx, jy, rho)
            ez, bx_half, by_half = fdtd_tm(ez, bx_half, by_half, jz)
            ex, ey = poisson_corrector(ex, ey, rho)
            bx = 0.5*(bx_old + bx_half)
            by = 0.5*(by_old + by_half)
            bz = 0.5*(bz_old + bz_half)

        # ======================================
        # Save Into List
        # ======================================
        # ex2, ey2, ez2, by2, bz2 = field_energy(ex, ey, ez, by, bz)
        # save_vars = {"x": x, "xi": xi, "ex": ex, "ey": ey, "ez": ez,
        #              "by": by, "bz": bz, "phi": phi, "vx": vx, "vy": vy,
        #              "vz": vz, "vxi": vxi, "vyi": vyi, "vzi": vzi,
        #              "rhoe": rhoe, "rhoi": rhoi, "rhoei": rho, "ake": ake,
        #              "aki": aki, "ex2": ex2, "ey2": ey2, "ez2": ez2,
        #              "by2": by2, "bz2": bz2}
        save_vars = {"ex": ex, "ey": ey, "ez": ez, "bx": bx,
                     "by": by, "bz": bz, "phi": phi, "rhoe": rhoe,
                     "rhoi": rhoi, "rhoei": rho}

        for key, value in save_vars.items():
            save[key].append(value.copy())

    # ======================================
    # Convert List to Array
    # ======================================
    save = {key: np.array(value) for key, value in save.items()}

    # ======================================
    # Make Animation and Save Figures
    # ======================================
    # save_animation(save, index, dx, save_fig_path)
    # save_dispersion(save, index, dx, save_fig_path)
    # save_phase_speed(vx, vy, vxi,vyi, save_fig_path)
    # save_field_plot(save, save_fig_path)
    # np.savetxt(os.path.join(save_fig_path, 'params.txt'), save['ex'], fmt='%.6e')


if __name__ == "__main__":
    main()
