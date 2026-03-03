# ==============================
# Parameters
# ==============================

np.random.seed(0)

L = 6
n_steps = 400
thermalization = 200
fields = np.linspace(-1.0, 1.0, 12)
temperatures = np.arange(0.0, 300.07, 0.07)

N = L * L

t = 1.0
J_AF = 0.1



# ==============================
# Neighbors (periodic BC)
# ==============================

neighbors = {}
for i in range(L):
    for j in range(L):
        neighbors[(i, j)] = [
            ((i+1) % L, j),
            ((i-1) % L, j),
            (i, (j+1) % L),
            (i, (j-1) % L)
        ]

# ==============================
# Spin utilities
# ==============================

def random_spin():
    v = np.random.normal(size=3)
    return v / np.linalg.norm(v)

def initialize():
    spins = np.random.normal(size=(L, L, 3))
    norms = np.linalg.norm(spins, axis=2)
    spins /= norms[:, :, None]
    return spins

# ==============================
# Local energy (with field)
# ==============================

def local_energy(spins, i, j, h):
    Si = spins[i, j]
    E = 0.0

    for ni, nj in neighbors[(i, j)]:
        Sj = spins[ni, nj]
        cos_theta = np.dot(Si, Sj)

        E += -t * np.sqrt((1 + cos_theta) / 2)
        E += J_AF * cos_theta

    E += -h * Si[2]  # Zeeman term (field along z)

    return E

# ==============================
# Monte Carlo step
# ==============================

def mc_step(spins, T, h):
    for _ in range(N):
        i = np.random.randint(L)
        j = np.random.randint(L)

        old_spin = spins[i, j].copy()
        old_E = local_energy(spins, i, j, h)

        spins[i, j] = random_spin()
        new_E = local_energy(spins, i, j, h)

        dE = new_E - old_E

        if dE > 0 and np.random.rand() > np.exp(-dE / T):
            spins[i, j] = old_spin

# ==============================
# Observables
# ==============================

def magnetization(spins):
    M = spins.sum(axis=(0, 1))
    return np.linalg.norm(M) / N

def magnetization_z(spins):
    return spins[:, :, 2].sum() / N

# ==============================
# 1️⃣ M(T) at zero field
# ==============================

M_vs_T = []

for T in temperatures:
    spins = initialize()

    for _ in range(thermalization):
        mc_step(spins, T, 0.0)

    M_acc = 0.0
    for _ in range(n_steps):
        mc_step(spins, T, 0.0)
        M_acc += magnetization(spins)

    M_vs_T.append(M_acc / n_steps)

# ==============================
# 2️⃣ M(H) for selected temperatures
# ==============================

temperatures_to_plot = [0.3, 0.8, 1.5]

MH_data = {}

for T in temperatures_to_plot:
    spins = initialize()
    M_vs_H = []

    for h in fields:
        for _ in range(thermalization):
            mc_step(spins, T, h)

        M_acc = 0.0
        for _ in range(n_steps):
            mc_step(spins, T, h)
            M_acc += magnetization_z(spins)

        M_vs_H.append(M_acc / n_steps)

    MH_data[T] = M_vs_H

# ==============================
# Plot both figures
# ==============================

fig, axes = plt.subplots(1, 2, figsize=(12,5))

# M(T)
axes[0].plot(temperatures, M_vs_T, marker='o')
axes[0].set_xlabel("Temperature")
axes[0].set_ylabel("Magnetization")
axes[0].set_title("M(T) at h = 0")

# M(H)
for T in temperatures_to_plot:
    axes[1].plot(fields, MH_data[T], marker='o', label=f"T={T}")

axes[1].set_xlabel("Magnetic Field (h)")
axes[1].set_ylabel("M_z")
axes[1].set_title("M(H)")
axes[1].legend()

plt.tight_layout()
plt.show()
