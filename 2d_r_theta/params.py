import numpy as np
import matplotlib.pyplot as plt

# ===============================
# Simulation Setting (*c/wpe)
# ===============================
xmin = 1.0
xmax = 4.0

# Radial grid
dx = 0.1
nx = int(round((xmax - xmin) / dx))
x0 = int(round(xmin / dx))
r = np.linspace(xmin, xmax, nx + 1)
rh = np.linspace(xmin-0.5*dx, xmax+0.5*dx, nx + 2)

# Azimuthal grid
ny = 2**8
dy = 2.0 * np.pi / ny
th = np.arange(ny) * dy
R, TH = np.meshgrid(r, th, indexing="ij")

# Time grid
nt = 2**13
cfl = 0.5
dt = cfl / np.sqrt(1.0/dx**2 + 1.0/(xmin*dy)**2)

# Magnetic field direction
theta = 90

# Particle number
nptcl = 2**14

# ratio of time step to radial grid spacing
dtdr = dt / dx

# Volume elements
index = np.arange(x0, x0+nx+1, 1)
vjk = r*dx*dy                    # integer grid volume elements
vjk[0] = (r[0]*dx/2 + dx**2/8)*dy
vjk[-1] = (r[-1]*dx/2 - dx**2/8)*dy
vjhk = rh*dx*dy           # half grid volume elements

# ES or EM
mode = "ES"

# ===============================
# Electron
# ===============================
wpe = 1.0
wce0 = -1.0
vth = 0.1
qme = -1.0                      # Normalized electron q/m
qe = np.pi*(xmax**2 - xmin**2)\
    *wpe*wpe/(nptcl*qme)        # Electron macroparticle charge

# ===============================
# Ion
# ===============================
mass_ratio = 10.0              # mi/me
temp_ratio = 0.1                # Ti/Ti
Z = 1                           # Ion charge state
qmi = Z/mass_ratio              # Normalized ion q/m
qi = - qe                       # Ion macroparticle charge
wpi = wpe*np.sqrt(Z/mass_ratio)
wci0 = -wce0*Z/mass_ratio
vthi = vth*np.sqrt(temp_ratio/mass_ratio)

# ===============================
# Others
# ===============================
# save_path = r'C:\Users\shimooka\OneDrive - Kyushu University (1)\PIC\Result'
save_path = r'C:\Users\kasik\OneDrive - Kyushu University\PIC\Result'
flag = True
bounds = [-6, -2]
seed = 0
dt_skip = 10
fps = 10
interval = 50
fontsize = 24
s = 1
bins = 100
Tmax = 6


if __name__ == "__main__":
    from viz import plot_mesh, plot_cfl, numerical_diagnostics
    # plot_mesh(xmin, xmax, nx, ny, dy)
    # plot_cfl()
    # numerical_diagnostics(xmin, xmax, nx, ny, dt, nt, wpe, wce0, vth, nptcl,
    #     mass_ratio, temp_ratio,Z=Z)
    print('vjk', vjk)
    print(np.sum(vjk)*ny, np.pi*(xmax**2 - xmin**2))
    print(vjk.shape, vjhk.shape)