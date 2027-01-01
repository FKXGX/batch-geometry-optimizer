"""One layer of the joint rule. NumPy, in-place update with no framework dependency.
X: [samples, in], D: [samples, out] gradient w.r.t. preactivations of mean loss.
W and velocity: [in, out]. Start velocity with zeros_like(W).
Compute all factors before changing weights. Standard backward propagation always
uses original errors, never filtered errors. Frozen benchmark code is in lab.py.
"""
import numpy as np

def joint_step(W, velocity, X, D, lr, *, error_weight=1.0, decay=0.01):
    b = len(X)
    if not b or len(D) != b or W.shape != (X.shape[1], D.shape[1]) or velocity.shape != W.shape:
        raise ValueError('incompatible sample and parameter dimensions')
    if b > 256:
        R = X.T @ D
    else:
        A = X @ X.T
        A *= b / (np.trace(A) + 1e-20)
        B = D @ D.T
        B *= b / (np.trace(B) + 1e-20)
        if error_weight == 'adaptive':
            error_weight = b / max(b, float(np.vdot(B, B)))
        if error_weight < 0:
            raise ValueError('use a non-negative weight')
        K = np.eye(b, dtype=X.dtype) + (A + error_weight * B)
        R = X.T @ np.linalg.solve(K, D)
    velocity *= 0.9
    velocity += 0.1 * R
    Z = 0.7 * velocity + 0.3 * R
    direction = Z / np.sqrt(np.mean(Z * Z, axis=0) + 1e-16)
    W *= 1 - lr * decay
    W -= lr * direction
