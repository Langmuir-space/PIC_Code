import numpy as np
import matplotlib.pyplot as plt

# ===============================
# Simulation Setting (*c/wpe)
# ===============================
xmin = 1.0
xmax = 5.0

# Radial grid
dx = 0.1
nx = int(round((xmax - xmin) / dx))
x0 = int(round(xmin / dx))
r = np.linspace(xmin, xmax, nx + 1)

# Azimuthal grid
ny = 2**6
dy = 2.0 * np.pi / ny
th = np.arange(ny) * dy
R, TH = np.meshgrid(r, th, indexing="ij")

# Time grid
nt = 2**10
dt = 0.5 * dx

# Magnetic field direction
theta = 90

# Particle number
nptcl = 2**17

# ratio of time step to radial grid spacing
dtdr = dt / dx

# Volume elements
index = np.arange(x0, x0+nx+1, 1)
vj = 2*np.pi*index*dx**2
if index[0] == 0:
    vj[0] = 0.25*np.pi*dx**2

print('xmin:', xmin, 'xmax:', xmax, 'len:', xmax - xmin)
print('dx:', dx, 'nx:', nx, 'dy:', dy, 'ny:', ny, 'nt:', nt, 'dt:', dt)

# ===============================
# Electron
# ===============================
wce0 = -1.0                     # Gyro Frequency
wpe = 1.0                       # Plasma Frequency c=wpe=e/m0=0
vth = 0.1                       # Thermal Speed
qme = -1.0                      # Electron Standard q/me=1
qe = np.pi*(xmax**2 - xmin**2)*wpe*wpe/(nptcl*qme)  # Electric Charge of an Electron

# ===============================
# Ion
# ===============================
mi = 10                         # Ion Mass mi/me
wci0 = - wce0/mi                # Gyro Frequency
wpi = wpe/np.sqrt(mi)           # Plasma Frequency
vthi = vth/np.sqrt(mi)          # Thermal Speed
qmi = - qme/mi                  # Electron Standard q/mi
qi = - qe                       # Electric Charge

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
    r = np.linspace(xmin, xmax, nx + 1)
    th = np.arange(ny + 1) * dy
    R, TH = np.meshgrid(r, th, indexing="ij")
    X = R * np.cos(TH)
    Y = R * np.sin(TH)

    plt.figure(figsize=(8, 8))

    # Radial grid lines
    plt.plot(X, Y, color="black", linewidth=0.3)

    # Azimuthal grid lines
    plt.plot(X.T, Y.T, color="black", linewidth=0.3)

    plt.xlabel(r"$x$", fontsize=20)
    plt.ylabel(r"$y$", fontsize=20)
    plt.tick_params(labelsize=15)

    plt.axis("equal")
    plt.tight_layout()
    plt.show()
    print('xmin:', xmin, 'xmax:', xmax, 'len:', xmax - xmin)
    print('dx:', dx, 'nx:', nx, 'dy:', dy, 'ny:', ny, 'nt:', nt, 'dt:', dt)