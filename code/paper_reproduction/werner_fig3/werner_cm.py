"""Werner & Jansson (2009) estimator (6): covariance matching with (asymptotically) optimal weighting, Sec. 5-6.

REPRODUCTION ONLY. Per the proposal (Sec. 5.3) this is not the project's learner (Member 3 uses one simple method).

Model: R0 = Psi (A kron B) Psi^H + s2 I, A and B Hermitian. With Hermitian bases {E_i} (n x n) and {F_j} (m x m),
A kron B = sum_ij Phi_ij (E_i kron F_j) with Phi = a b^T (real, rank one).
  1. Weighted LS (eq. 24/26): minimise || Q^{1/2} (R_hat - sum Phi_ij M_ij - s2 I) Q^{1/2} ||_F^2 over real (Phi, s2),
     M_ij = Psi (E_i kron F_j) Psi^H. Linear in (vec Phi, s2) -> real least squares. Concentrating s2 out gives
     the unconstrained Phi_hat (eq. 36) and the weight Omega (eq. 38) = Hessian of the criterion in vec Phi.
  2. Weighted low-rank approximation (eq. 38), done as in the paper: ONE Gauss-Newton step (eq. 44) from a
     consistent initial rank-one estimate: [a;b] += pinv(J^T Omega J) J^T Omega (phi_hat - kron(a,b)),
     J = d kron(a,b)/d[a;b]; pinv because of the scale ambiguity (C11).
     (We first iterated alternating weighted LS to convergence instead. That is asymptotically equivalent
     (Theorem 2) but over-fits the noisy Omega at small N: 0.44 vs 0.30 at N = 20. See paper_reproduction/LOG.md R2c.)
  3. Two passes (Sec. 6): pass 1 with Q = I gives the initial unweighted rank-one estimate and s2_init; pass 2 uses
     Q = (Psi (A_init kron B_init) Psi^H + s2_init I)^-1 (eq. 55), applied through its Hermitian square root.
"""
import numpy as np

from werner_crb import hermitian_basis


class CovarianceMatching:
    def __init__(self, Psi, n, m, wlra_iters=30):
        self.n, self.m, self.Psi, self.iters = n, m, Psi, wlra_iters
        self.EA, self.EB = hermitian_basis(n), hermitian_basis(m)
        self.M = [Psi @ np.kron(Ea, Eb) @ Psi.conj().T for Ea in self.EA for Eb in self.EB]   # row-major (i, j)

    def _weighted_ls(self, R_hat, Qh):
        """Returns Phi_hat (n^2 x m^2), Omega (n^2 m^2 x n^2 m^2), s2_hat for weighting Q = Qh^2."""
        cols = [(Qh @ Mij @ Qh).ravel() for Mij in self.M] + [(Qh @ Qh).ravel()]
        G = np.column_stack(cols)
        G = np.vstack([G.real, G.imag])
        yv = (Qh @ R_hat @ Qh).ravel()
        yv = np.concatenate([yv.real, yv.imag])
        x, *_ = np.linalg.lstsq(G, yv, rcond=None)
        Gp, g = G[:, :-1], G[:, -1:]
        P = np.eye(G.shape[0]) - g @ g.T / float((g.T @ g).item())        # concentrate s2 out
        Omega = Gp.T @ P @ Gp
        return x[:-1].reshape(len(self.EA), len(self.EB)), Omega, float(x[-1])

    def _wlra(self, Phi, Omega):
        """Rank-one a b^T closest to Phi in the Omega-weighted norm (alternating weighted least squares)."""
        U, s, Vt = np.linalg.svd(Phi)
        a, b = np.sqrt(s[0]) * U[:, 0], np.sqrt(s[0]) * Vt[0, :]
        phi = Phi.ravel()
        nA, nB = len(a), len(b)
        for _ in range(self.iters):
            Ba = np.kron(np.eye(nA), b[:, None])                          # kron(a, b) = Ba @ a
            a = np.linalg.solve(Ba.T @ Omega @ Ba, Ba.T @ Omega @ phi)
            Ab = np.kron(a[:, None], np.eye(nB))                          # kron(a, b) = Ab @ b
            b = np.linalg.solve(Ab.T @ Omega @ Ab, Ab.T @ Omega @ phi)
        return a, b

    def _factors(self, a, b):
        A = sum(ai * E for ai, E in zip(a, self.EA))
        B = sum(bj * E for bj, E in zip(b, self.EB))
        return A, B

    def estimate(self, R_hat):
        """R_hat: sample covariance of vec(Y_t) (eq. 11). Returns the estimate of R_H = A kron B."""
        # pass 1: Q = I, unweighted rank-one initial estimate (Sec. 6)
        Phi, _, s2 = self._weighted_ls(R_hat, np.eye(R_hat.shape[0]))
        U, s, Vt = np.linalg.svd(Phi)
        a, b = np.sqrt(s[0]) * U[:, 0], np.sqrt(s[0]) * Vt[0, :]
        A, B = self._factors(a, b)
        # pass 2: Q = (Psi (A kron B) Psi^H + s2 I)^-1 (eq. 55), used through its Hermitian square root
        C = self.Psi @ np.kron(A, B) @ self.Psi.conj().T + max(s2, 1e-6) * np.eye(R_hat.shape[0])
        w, V = np.linalg.eigh((C + C.conj().T) / 2)
        Qh = (V / np.sqrt(np.clip(w, 1e-9, None))) @ V.conj().T
        Phi, Omega, _ = self._weighted_ls(R_hat, Qh)
        # one Gauss-Newton step on the WLRA criterion (eq. 44)
        J = np.hstack([np.kron(np.eye(len(a)), b[:, None]), np.kron(a[:, None], np.eye(len(b)))])
        step = np.linalg.pinv(J.T @ Omega @ J, rcond=1e-10) @ (J.T @ Omega @ (Phi.ravel() - np.kron(a, b)))
        A, B = self._factors(a + step[:len(a)], b + step[len(a):])
        return np.kron(A, B)
