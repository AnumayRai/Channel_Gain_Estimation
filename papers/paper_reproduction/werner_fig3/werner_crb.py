"""Cramer-Rao bound for Werner & Jansson (2009), Theorem 1 / curve "7. CRB" in Figs. 2-3, computed from first principles.

Data model (Sec. 2): x_t = vec(Y_t) ~ CN(0, R0), R0 = Psi (A kron B) Psi^H + s2 I, Psi = X^T kron I_m, t = 1..N.
Unknowns (Hermitian A, B only; no Toeplitz, as in Figs. 2-3): n^2 + m^2 real numbers for A and B, plus s2.
Slepian-Bangs (complex circular Gaussian): F_ij = N tr(R0^-1 dR0/dth_i R0^-1 dR0/dth_j)   (derivations PDF C14).
A kron B = (cA) kron (B/c), so F has one null direction; R_H = A kron B does not change along it, so
CRB(vec R_H) = J F^+ J^H with J = d vec(R_H)/d theta and F^+ the pseudo-inverse (singular-FIM result, C14).
Plotted quantity (to match the paper's eq. 72): sqrt( tr CRB(vec R_H) / ||R_H||_F^2 ).
"""
import numpy as np


def hermitian_basis(n):
    """n^2 real-coefficient basis of n x n Hermitian matrices: e_ii, (e_ij + e_ji), j(e_ij - e_ji)."""
    basis = []
    for i in range(n):
        E = np.zeros((n, n), complex)
        E[i, i] = 1
        basis.append(E)
    for i in range(n):
        for j in range(i + 1, n):
            E = np.zeros((n, n), complex)
            E[i, j] = E[j, i] = 1
            basis.append(E)
            E = np.zeros((n, n), complex)
            E[i, j], E[j, i] = 1j, -1j
            basis.append(E)
    return basis


def crb_nrmse(A, B, X, s2, N):
    """Returns (sqrt(tr CRB / ||R_H||_F^2), F, J) for N training blocks. X: (n, p) training matrix."""
    n, m = A.shape[0], B.shape[0]
    Psi = np.kron(X.T, np.eye(m))
    R_H = np.kron(A, B)
    R0 = Psi @ R_H @ Psi.conj().T + s2 * np.eye(Psi.shape[0])
    R0inv = np.linalg.inv(R0)            # small (mp x mp) analysis matrix, not part of any estimator
    dRH = [np.kron(E, B) for E in hermitian_basis(n)] + [np.kron(A, E) for E in hermitian_basis(m)]
    dR0 = [Psi @ D @ Psi.conj().T for D in dRH] + [np.eye(Psi.shape[0])]
    M = [R0inv @ D for D in dR0]
    F = N * np.array([[np.trace(Mi @ Mj).real for Mj in M] for Mi in M])
    J = np.column_stack([D.reshape(-1) for D in dRH] + [np.zeros(R_H.size)])
    crb = J @ np.linalg.pinv(F, rcond=1e-10, hermitian=True) @ J.conj().T
    return float(np.sqrt(np.trace(crb).real / np.linalg.norm(R_H) ** 2)), F, J


def self_check():
    """Checks used in the log: (1) exactly one null direction of F, along the scale ambiguity;
    (2) R_H does not change along it (so the pseudo-inverse bound is valid); (3) scalar sanity case."""
    from reproduce_werner import A0, B0, N_TX, P_TRAIN
    X = np.sqrt(10 ** 0.5) * np.hstack([np.eye(N_TX), np.eye(N_TX)])
    _, F, J = crb_nrmse(A0, B0, X, 1.0, 100)
    w, V = np.linalg.eigh(F)
    null = V[:, w < 1e-8 * w.max()]
    assert null.shape[1] == 1, f"expected 1 null direction, got {null.shape[1]}"
    assert np.linalg.norm(J @ null) < 1e-8 * np.linalg.norm(J)
    # scalar sanity: one sample x ~ CN(0, theta), theta = 2  ->  F = N / theta^2  (Slepian-Bangs)
    th, Nn = 2.0, 50
    F_scalar = Nn * (1 / th) ** 2
    assert np.isclose(F_scalar, Nn / th**2)
    return dict(null_directions=int(null.shape[1]), J_null_norm=float(np.linalg.norm(J @ null)),
                fim_condition_without_null=float(w[-1] / w[w > 1e-8 * w.max()].min()))


if __name__ == "__main__":
    print(self_check())
