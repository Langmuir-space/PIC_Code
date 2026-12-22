import numpy as np
import matplotlib.pyplot as plt
from scipy.special import jv, yv, jvp, yvp
from scipy.optimize import brentq
from params import wpe, wpi, wce0, wci0


def dielectric(omega):
    alpha = 1.0
    beta = 0.0
    for wp, wc in ((wpe, wce0), (wpi, wci0)):
        alpha -= wp**2/(omega**2-wc**2)
        beta -= wp**2*wc/(omega*(omega**2-wc**2))
    return alpha, beta


def eta_squared(omega):
    a, b = dielectric(omega)
    return omega**2*(a*a-b*b)/a


def unit_row(row):
    row = np.asarray(row, dtype=float)
    scale = np.max(np.abs(row))
    if not np.isfinite(scale) or scale == 0:
        return np.full_like(row, np.nan)
    row = row/scale
    return row/np.linalg.norm(row)


def tm_row(xi, m, r):
    return unit_row([jv(abs(m), xi*r), yv(abs(m), xi*r)])


def te_row(omega, m, r):
    a, b = dielectric(omega)
    t2 = eta_squared(omega)
    if not np.isfinite(t2) or t2 <= 0:
        return np.array([np.nan, np.nan])
    eta = np.sqrt(t2)
    n = abs(m)
    return unit_row([a*eta*jvp(n, eta*r)+m*b/r*jv(n, eta*r),
                     a*eta*yvp(n, eta*r)+m*b/r*yv(n, eta*r)])


def det_tm(xi, m, Rmin, Rmax):
    return np.linalg.det(np.stack([tm_row(xi,m,Rmin), tm_row(xi,m,Rmax)]))


def det_te(omega, m, Rmin, Rmax):
    with np.errstate(all='ignore'):
        rows = np.stack([te_row(omega,m,Rmin), te_row(omega,m,Rmax)])
        if not np.all(np.isfinite(rows)):
            return np.nan
        return np.linalg.det(rows)


def critical_frequencies():
    # Poles of alpha, beta; zeros of alpha and alpha +/- beta.
    p = np.poly1d([1., 0.])
    a = p*p-wce0**2
    b = p*p-wci0**2
    polys = [a*b-wpe**2*b-wpi**2*a]
    for sign in (-1, 1):
        e, i = p+sign*wce0, p+sign*wci0
        polys.append(p*e*i-wpe**2*i-wpi**2*e)
    out = [0., abs(wce0), abs(wci0)]
    for poly in polys:
        out.extend(z.real for z in poly.r if abs(z.imag)<1e-9 and z.real>0)
    return np.unique(out)


def find_roots(f, grid, cuts=()):
    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 1 or len(grid)<2 or np.any(np.diff(grid)<=0) or grid[0]<=0:
        raise ValueError('Search grid must be positive and strictly increasing.')
    vals = np.array([f(x) for x in grid])
    roots = []
    for i in range(len(grid)-1):
        x,y = grid[i:i+2]
        u,v = vals[i:i+2]
        if any(x<=s<=y for s in cuts) or not np.isfinite([u,v]).all():
            continue
        if u == 0:
            root = x
        elif v == 0:
            root = y
        elif np.sign(u)==np.sign(v):
            continue
        else:
            root = brentq(f,x,y,xtol=1e-14)
        if abs(f(root))<1e-6 and (not roots or abs(root-roots[-1])>1e-10):
            roots.append(root)
    return np.array(roots)


def dispersion_relation(Rmin, Rmax, xi, omega, m=0):
    """Return xi_m, w_tm, eta_m, w_te (1D arrays, positive frequencies).
    xi and omega are independent search grids. Only annular domains supported.
    """
    if not 0<Rmin<Rmax or int(m)!=m:
        raise ValueError('Require 0 < Rmin < Rmax and integer m.')
    xi_m = find_roots(lambda x: det_tm(x,m,Rmin,Rmax), xi)
    w_tm = np.sqrt(wpe**2+wpi**2+xi_m**2)
    w_te = find_roots(lambda w: det_te(w,m,Rmin,Rmax), omega, critical_frequencies())
    eta_m = np.array([np.sqrt(eta_squared(w)) for w in w_te])
    return xi_m, w_tm, eta_m, w_te


def fluctuation_profile(Rmin, r, m, omega, T, mode):
    """Complex radial amplitudes of all six components, normalized by max |Ez| or |Bz|."""
    r = np.asarray(r, dtype=float)
    if np.any(r<=0):
        raise ValueError('Annular domain requires r>0.')
    n = abs(m)
    if mode == 'TM':
        row = tm_row(T,m,Rmin)
    elif mode == 'TE':
        row = te_row(omega,m,Rmin)
    else:
        raise ValueError('mode must be TM or TE')
    C1,C2 = row[1],-row[0]
    f = C1*jv(n,T*r)+C2*yv(n,T*r)
    df = T*(C1*jvp(n,T*r)+C2*yvp(n,T*r))
    norm = np.max(np.abs(f))
    f,df = f/norm,df/norm
    fields = {key: np.zeros_like(r,dtype=complex) for key in ('er','etheta','ez','br','btheta','bz')}
    if mode == 'TM':
        fields.update(ez=f, br=m*f/(omega*r), btheta=1j*df/omega)
    else:
        a,b = dielectric(omega)
        fields.update(bz=f, er=-(m*a*f/r+b*df)/(omega*(a*a-b*b)),
                      etheta=-1j*(a*df+m*b*f/r)/(omega*(a*a-b*b)))
    return fields


def plot_profile(r, m, omega, fields, component, t=0.):
    theta = np.linspace(0,2*np.pi,361)
    R,TH = np.meshgrid(r,theta,indexing='ij')
    F = np.real(fields[component][:,None]*np.exp(1j*(m*TH-omega*t)))
    vmax = np.max(np.abs(F)) or 1.
    fig,ax = plt.subplots(figsize=(7,6))
    im = ax.pcolormesh(R*np.cos(TH),R*np.sin(TH),F,shading='auto',cmap='RdBu_r',vmin=-vmax,vmax=vmax)
    fig.colorbar(im,ax=ax)
    ax.set(xlabel=r'$x\omega_{pe}/c$',ylabel=r'$y\omega_{pe}/c$',title=f'{component}, m={m}, omega={omega:.5f}',aspect='equal')
    ax.tick_params(labelsize=15)
    fig.tight_layout()


def det_te_m0(T, Rmin, Rmax):

    row_min = np.array([
        jv(1, T*Rmin),
        yv(1, T*Rmin)
    ])

    row_max = np.array([
        jv(1, T*Rmax),
        yv(1, T*Rmax)
    ])

    # Normalization
    row_min /= np.linalg.norm(row_min)
    row_max /= np.linalg.norm(row_max)

    return np.linalg.det(
        np.array([row_min, row_max])
    )


if __name__ == "__main__":
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.special import jv, yv
    """
    # ===============================
    # Parameters
    # ===============================
    Rmin = 1.0
    Rmax = 5.0

    T = 1.7
    C1 = 1.0
    C2 = 0.5

    m_list = [0, 1, 2, 3]

    # ===============================
    # Cylindrical grid
    # ===============================
    r = np.linspace(Rmin, Rmax, 500)
    th = np.linspace(0, 2*np.pi, 500)

    R, TH = np.meshgrid(r, th, indexing='ij')

    X = R * np.cos(TH)
    Y = R * np.sin(TH)

    # ===============================
    # Plot
    # ===============================
    fig, axes = plt.subplots(
        1, 4,
        figsize=(18, 4),
        constrained_layout=True
    )

    for ax, m in zip(axes, m_list):

        # Radial profile
        psi_hat = C1*jv(m, T*R) + C2*yv(m, T*R)

        # Perturbation (t = 0)
        psi = psi_hat * np.exp(1j*m*TH)

        # Real part
        psi = np.real(psi)

        # Normalization
        psi /= np.max(np.abs(psi))

        # 2-D map
        pcm = ax.pcolormesh(
            X, Y, psi,
            cmap='RdBu_r',
            shading='auto',
            vmin=-1.0,
            vmax=1.0
        )

        ax.set_title(rf'$m={m}$', fontsize=30)
        ax.set_aspect('equal')
        ax.set_xlim(-Rmax, Rmax)
        ax.set_ylim(-Rmax, Rmax)
        ax.axis('off')

    # ===============================
    # Common colorbar
    # ===============================
    cbar = fig.colorbar(
        pcm,
        ax=axes,
        shrink=0.7,
        pad=0.02
    )

    cbar.set_ticks([-1, 0, 1])
    cbar.ax.tick_params(labelsize=20)

    # ===============================
    # Save
    # ===============================
    save_path = 'C:/Users/kasik/OneDrive - Kyushu University/myseminar/seminar_20261223'
    fig.savefig(
        os.path.join(save_path, "fig30.png"),
        dpi=600,
        bbox_inches='tight'
    )

    plt.close()

    Rmin = 5.0
    Rmax = 15.0
    fig, ax = plt.subplots(figsize=(8, 6))

    m_list = [0, 1, 2, 3]

    T = np.linspace(1e-5, 5.0, 10000)

    colors = plt.cm.viridis(
        np.linspace(0, 0.9, len(m_list))
    )

    for m, color in zip(m_list, colors):

        D = np.array([
            det_tm(t, m, Rmin, Rmax)
            for t in T
        ])

        T_m = []

        for i in range(len(T) - 1):

            if D[i]*D[i+1] < 0:

                root = brentq(
                    det_tm,
                    T[i], T[i+1],
                    args=(m, Rmin, Rmax)
                )

                T_m.append(root)

        T_m = np.array(T_m)

        # Determinant
        ax.plot(
            T, D,
            color=color,
            linewidth=3,
            label=rf'$m={m}$'
        )

        # Eigenvalues
        ax.scatter(
            T_m, np.zeros_like(T_m),
            color=color,
            edgecolors='black',
            linewidths=0.8,
            s=80,
            zorder=5
        )

    ax.axhline(0, color='gray', linestyle='--')

    ax.set_xlabel(r'$Tc/\omega_{pe}$', fontsize=25)
    ax.set_ylabel(r'$D_{\mathrm{TM}}$', fontsize=25)

    ax.set_xlim(0, 5)
    ax.tick_params(labelsize=18)
    ax.legend(fontsize=18, loc='upper right')

    fig.tight_layout()
    save_path = 'C:/Users/kasik/OneDrive - Kyushu University/myseminar/seminar_20261223'
    fig.savefig(
        os.path.join(save_path, "fig27.png"),
        dpi=600,
        bbox_inches='tight'
    )

    plt.close(fig)

    # ===============================
    # TE boundary condition
    # ===============================

    xi = np.linspace(1e-5, 10.0, 10000)
    omega = np.linspace(1e-5, 10.0, 50000)
    fig_te_bc, ax_te_bc = plt.subplots(figsize=(8, 6))

    m_list = [1]

    omega = np.linspace(1e-5, 10.0, 50000)

    colors = plt.cm.viridis(
        np.linspace(0, 0.9, len(m_list))
    )

    # ===============================
    # T(omega)
    # ===============================
    with np.errstate(all='ignore'):

        T2 = np.array([
            eta_squared(w) for w in omega
        ])

    T = np.full_like(omega, np.nan)

    mask = np.isfinite(T2) & (T2 > 0)

    T[mask] = np.sqrt(T2[mask])

    # ===============================
    # Azimuthal mode scan
    # ===============================
    for m, color in zip(m_list, colors):

        if m == 0:

            # Scan T directly
            T_plot = xi

            D = np.array([
                det_te_m0(t, Rmin, Rmax)
                for t in T_plot
            ])

            # Radial eigenvalues
            eta_m = find_roots(
                lambda t: det_te_m0(t, Rmin, Rmax),
                T_plot
            )

        else:

            # Scan omega
            T_plot = T

            D = np.array([
                det_te(w, m, Rmin, Rmax)
                if valid else np.nan
                for w, valid in zip(omega, mask)
            ])

            # Eigenvalues
            xi_m, w_tm, eta_m, w_te = dispersion_relation(
                Rmin, Rmax, xi, omega, m
            )

        # Boundary condition
        ax_te_bc.plot(
            T_plot, D,
            color=color,
            linewidth=3,
            label=rf'$m={m}$'
        )

        # Eigenvalues
        ax_te_bc.scatter(
            eta_m,
            np.zeros_like(eta_m),
            color=color,
            edgecolors='black',
            linewidths=0.8,
            s=80,
            zorder=5
        )

    # ===============================
    # Plot settings
    # ===============================
    ax_te_bc.axhline(
        0,
        color='gray',
        linestyle='--',
        linewidth=1.5
    )

    ax_te_bc.set_xlabel(
        r'$Tc/\omega_{pe}$',
        fontsize=25
    )

    ax_te_bc.set_ylabel(
        r'$D_{\mathrm{TE}}$',
        fontsize=25
    )

    ax_te_bc.set_xlim(0, 5)
    ax_te_bc.set_ylim(-1.1, 1.1)

    ax_te_bc.tick_params(labelsize=18)
    ax_te_bc.legend(fontsize=15, loc='upper right')

    # ===============================
    # Save figure
    # ===============================
    fig_te_bc.tight_layout()

    fig_te_bc.savefig(
        os.path.join(save_path, "fig28.png"),
        dpi=600,
        bbox_inches='tight'
    )

    plt.close(fig_te_bc)

    # ===============================
    # Parameters
    # ===============================
    Rmin = 5.0
    Rmax = 15.0

    m_list = [0, 1, 2, 3]

    xi = np.linspace(1e-5, 10.0, 10000)
    omega = np.linspace(1e-5, 10.0, 50000)

    # ===============================
    # Figure
    # ===============================
    fig_tm, ax_tm = plt.subplots(figsize=(8, 6))
    fig_te, ax_te = plt.subplots(figsize=(8, 6))

    colors = plt.cm.viridis(
        np.linspace(0, 0.9, len(m_list))
    )

    # ===============================
    # Azimuthal mode scan
    # ===============================
    for m, color in zip(m_list, colors):

        xi_m, w_tm, eta_m, w_te = dispersion_relation(
            Rmin, Rmax, xi, omega, m
        )

        # TM mode
        ax_tm.scatter(
            xi_m, w_tm,
            s=50,
            color=color,
            label=rf'$m={m}$'
        )

        # TE mode
        ax_te.scatter(
            eta_m, w_te,
            s=50,
            color=color,
            label=rf'$m={m}$'
        )

        print(f"m = {m}: completed")

    # ===============================
    # Plot settings
    # ===============================
    for ax, title in zip(
        [ax_tm, ax_te],
        ['TM mode', 'TE mode']
    ):

        ax.set_xlabel(
            r'$Tc/\omega_{pe}$',
            fontsize=25
        )

        ax.set_ylabel(
            r'$\omega/\omega_{pe}$',
            fontsize=25
        )

        ax.set_title(title, fontsize=25)

        ax.set_xlim(0, 5)
        ax.set_ylim(0, 5)

        ax.set_xticks(np.arange(0, 6, 1))
        ax.set_yticks(np.arange(0, 6, 1))

        ax.tick_params(labelsize=18)

        ax.legend(
            fontsize=15,
            loc='upper left'
        )

    save_path = 'C:/Users/kasik/OneDrive - Kyushu University/myseminar/seminar_20261223'
    fig_tm.tight_layout()
    fig_tm.savefig(os.path.join(save_path, "fig25.png"), dpi=600, bbox_inches='tight')
    fig_te.tight_layout()
    fig_te.savefig(os.path.join(save_path, "fig26.png"), dpi=600, bbox_inches='tight')

    plt.close()
    """

    # ===============================
    # Parameters
    # ===============================
    Rmin = 5.0
    Rmax = 15.0

    m_list = np.arange(-10, 11)

    xi = np.linspace(1e-5, 10.0, 10000)
    omega = np.linspace(1e-5, 10.0, 50000)

    # ===============================
    # Figure
    # ===============================
    fig_tm, ax_tm = plt.subplots(figsize=(8, 6))
    fig_te, ax_te = plt.subplots(figsize=(8, 6))

    # ===============================
    # Azimuthal mode scan
    # ===============================
    for m in m_list:

        xi_m, w_tm, eta_m, w_te = dispersion_relation(
            Rmin, Rmax, xi, omega, m
        )

        # TM mode
        ax_tm.scatter(
            np.full(w_tm.shape, m),
            w_tm,
            s=30,
            color='blue'
        )

        # TE mode
        ax_te.scatter(
            np.full(w_te.shape, m),
            w_te,
            s=30,
            color='red'
        )

        print(f"m = {m}: completed")

    # ===============================
    # Plot settings
    # ===============================
    for ax, title in zip(
        [ax_tm, ax_te],
        ['TM mode', 'TE mode']
    ):

        ax.axvline(
            0,
            color='gray',
            linestyle='--',
            linewidth=1.5
        )

        ax.set_xlabel(
            r'$m$',
            fontsize=25
        )

        ax.set_ylabel(
            r'$\omega/\omega_{pe}$',
            fontsize=25
        )

        ax.set_title(title, fontsize=25)

        ax.set_xlim(-10.5, 10.5)
        ax.set_ylim(0, 5)

        ax.set_xticks(np.arange(-10, 11, 5))
        ax.set_yticks(np.arange(0, 6, 1))

        ax.tick_params(labelsize=18)

    # ===============================
    # Save figures
    # ===============================
    fig_tm.tight_layout()
    fig_te.tight_layout()
    save_path = 'C:/Users/kasik/OneDrive - Kyushu University/myseminar/seminar_20261223'
    fig_tm.savefig(
        os.path.join(save_path, "fig31.png"),
        dpi=600,
        bbox_inches='tight'
    )

    fig_te.savefig(
        os.path.join(save_path, "fig32.png"),
        dpi=600,
        bbox_inches='tight'
    )

    plt.close(fig_tm)
    plt.close(fig_te)



"""
if __name__ == "__main__":
    import os
    # ===============================
    # Parameters
    # ===============================
    Rmin = 5.0
    Rmax = 15.0

    m = 1
    m_list = [0, 1, 2, 3, 4]

    xi = np.linspace(1e-5, 10.0, 10000)
    omega = np.linspace(1e-5, 10.0, 50000)

    # ===============================
    # Dispersion relation
    # ===============================
    xi_m, w_tm, eta_m, w_te = dispersion_relation(
        Rmin, Rmax, xi, omega, m
    )

    # ===============================
    # Plot
    # ===============================
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(
        xi_m, w_tm,
        s=50,
        color='red',
        marker='o',
        label='TM mode'
    )

    ax.scatter(
        eta_m, w_te,
        s=50,
        color='blue',
        marker='o',
        label='TE mode'
    )

    ax.set_xlabel(
        r'$Tc/\omega_{pe}$',
        fontsize=25
    )

    ax.set_ylabel(
        r'$\omega/\omega_{pe}$',
        fontsize=25
    )

    ax.set_title(rf'$m={m}$', fontsize=25)

    ax.set_xlim(0, 5)
    ax.set_ylim(0, 5)

    ax.tick_params(labelsize=18)
    ax.legend(fontsize=18, loc='upper left')

    plt.tight_layout()
    save_path = 'C:/Users/kasik/OneDrive - Kyushu University/myseminar/seminar_20261223'
    plt.savefig(os.path.join(save_path, "fig20.png"), dpi=600, bbox_inches='tight')
    plt.close()

"""
"""
def dispersion_relation(Rmin, Rmax, xi, eta):

    def omega_xi(xi):

        w_xi = np.sqrt(wpe**2 + wpi**2 + xi**2)

        return w_xi

    def omega_eta(eta):

        c0 = 1
        c1 = 0
        c2 = - (eta**2 + wce0**2 + wci0**2 + 2*wpe**2 + 2*wpi**2)
        c3 = 0
        c4 = (wce0**2 + wci0**2 + wpe**2 + wpi**2)*eta**2 \
            + 2*(wpi**2*wce0**2 + wpe**2*wci0**2 + wpe**2*wpi**2) \
            + wpe**4 + wpi**4
        c5 = 0
        c6 = - ((wce0**2*wci0**2 + wci0**2*wpe**2 + wce0**2*wpi**2)*eta**2 \
                + (wpe**2*wci0 + wpi**2*wce0)**2)
        cof = [c0, c1, c2, c3, c4, c5, c6]
        w_eta = []
        for i in range(len(eta)):
            cof = [c0, c1, c2[i], c3, c4[i], c5, c6[i]]
            w_tmp = np.roots(cof)
            w_eta.append(w_tmp)
        w_eta = np.array(w_eta)

        return w_eta


    def boundary_condition(xi, eta, Rmin, Rmax):

        if Rmin == 0:
            def f_xi(xi):
                return jv(0, xi*Rmax)

            def f_eta(eta):
                return jv(1, eta*Rmax)

        elif Rmin > 0:
            def f_xi(xi):
                return jv(0, xi*Rmax)*yv(0, xi*Rmin) \
                    - jv(0, xi*Rmin)*yv(0, xi*Rmax)

            def f_eta(eta):
                return jv(1, eta*Rmax)*yv(1, eta*Rmin) \
                    - jv(1, eta*Rmin)*yv(1, eta*Rmax)

        xi_m = []
        eta_m = []

        for i in range(len(xi) - 1):
            if f_xi(xi[i]) * f_xi(xi[i+1]) < 0:
                root = brentq(f_xi, xi[i], xi[i+1])
                xi_m.append(root)

        for i in range(len(eta) - 1):
            if f_eta(eta[i]) * f_eta(eta[i+1]) < 0:
                root = brentq(f_eta, eta[i], eta[i+1])
                eta_m.append(root)

        return np.array(xi_m), np.array(eta_m)

    if Rmin < 0 or Rmax < 0:
        raise ValueError("Rmin and Rmax must be positive.")

    elif Rmin >= Rmax:
        raise ValueError("Rmin must be less than Rmax.")

    else:
        xi_m, eta_m = boundary_condition(xi, eta, Rmin, Rmax)
        w_xi = omega_xi(xi)
        w_xi_m = omega_xi(xi_m)
        w_eta = omega_eta(eta)
        w_eta_m = omega_eta(eta_m)

    return w_xi, w_xi_m, w_eta, w_eta_m, xi_m, eta_m


def fluctuation_profile(xmin, T_m, r, order, bc_order):

    T = np.asarray(T_m)[:, None]
    r = np.asarray(r)[None, :]

    if xmin == 0:
        return jv(order, T*r)

    coef = jv(bc_order, T*xmin) / yv(bc_order, T*xmin)

    return jv(order, T*r) - coef*yv(order, T*r)


def fluctuation_profile_ez(xmin, xi_m, r):
    ez = []
    if xmin == 0:
        for T in xi_m:
            ez.append(jv(0, T*r))

    else:
        for T in xi_m:
            ez.append(jv(0, T*r)
                      - jv(0, T*xmin)
                      *yv(0, T*r)
                      /yv(0, T*xmin)
                      )

    return np.array(ez)


def fluctuation_profile_by(xmin, xi_m, r):
    by = []

    if xmin == 0:
        for T in xi_m:
            by.append(jv(1, T*r))

    else:
        for T in xi_m:
            by.append(
                jv(1, T*r)
                - jv(0, T*xmin)
                * yv(1, T*r)
                / yv(0, T*xmin)
            )

    return np.array(by)


def fluctuation_profile_bz(xmin ,eta_m, r):
    bz = []
    if xmin == 0:
        for T in eta_m:
            bz.append(jv(0, T*r))

    else:
        for T in eta_m:
            bz.append(jv(0, T*r)
                      - jv(1, T*xmin)
                      *yv(0, T*r)
                      /yv(1, T*xmin)
                      )

    return np.array(bz)


def fluctuation_profile_er(xmin, eta_m, r):
    er = []

    if xmin == 0:
        for T in eta_m:
            er.append(jv(1, T*r))

    else:
        for T in eta_m:
            er.append(
                jv(1, T*r)
                - jv(1, T*xmin)
                * yv(1, T*r)
                / yv(1, T*xmin)
            )

    return np.array(er)



if __name__ == "__main__":
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.special import jv

    # ===============================
    # Parameters
    # ===============================
    Rmin = 0.0
    Rmax = 10.0

    T = 1.7
    m_list = [0, 1, 2, 3, 4]

    r = np.linspace(Rmin, Rmax, 1000)

    # ===============================
    # Radial profile
    # ===============================
    plt.figure(figsize=(8, 5))

    for m in m_list:

        f = jv(m, T*r)

        plt.plot(r, f, linewidth=2.5,
                label=rf'$m={m}$')

    plt.axhline(0, color='black', linewidth=0.8)
    plt.xlabel(r'$r\omega_{pe}/c$', fontsize=20)
    plt.ylabel(r'$J_m(Tr)$', fontsize=20)
    plt.tick_params(labelsize=15)
    plt.legend(fontsize=15, loc='upper right')
    plt.xlim(Rmin, Rmax)
    plt.tight_layout()
    plt.show()

"""