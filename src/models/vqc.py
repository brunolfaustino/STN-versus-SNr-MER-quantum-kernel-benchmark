"""Shallow variational classifier for the E2 grid.

The circuit and the training budget are fixed in ``doc/experiment_log.md`` (entry
E2) and are not tuned on test results. The feature map is precomputed, since it
has no trainable parameters; gradients flow through the TwoLocal ansatz and the
classical head only.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

torch = None  # imported on first use, so a forked worker does not inherit an initialized runtime


def _ensure_torch():
    global torch
    if torch is None:
        import torch as _torch
        torch = _torch
from sklearn.metrics import f1_score

from src.kernels.qiskit_kernels import fast_states

ENCODING_PAULIS = {"z": ["Z"], "zz": ["Z", "ZZ"]}
ENCODINGS = ("z", "zz", "multi")
OPTIMIZERS = ("adam", "slsqp")
L2 = 1e-3
ADAM_LR = 0.02
ADAM_EPOCHS = 80
ADAM_BATCH = 128
SLSQP_ITERS = 40


def n_ansatz_params(n: int) -> int:
    """TwoLocal ry/rz, linear CNOT, one repetition: two rotation layers."""
    return 4 * n


# ---------------------------------------------------------------------------
# Feature maps (no trainable parameters)
# ---------------------------------------------------------------------------
def _rot_blocks(psi: np.ndarray, q: int, n: int):
    B = psi.shape[0]
    v = psi.reshape(B, 2 ** (n - q - 1), 2, 2**q)
    return v[:, :, 0, :], v[:, :, 1, :]


def _rot_join(a, b, n: int, q: int) -> np.ndarray:
    B = a.shape[0]
    out = np.empty((B, 2 ** (n - q - 1), 2, 2**q), dtype=np.complex128)
    out[:, :, 0, :] = a
    out[:, :, 1, :] = b
    return out.reshape(B, 2**n)


def multi_axis_states(U: np.ndarray) -> np.ndarray:
    """Product of RX(2u), RY(2u), RZ(2u) on each qubit, in that order."""
    U = np.asarray(U, dtype=float)
    B, n = U.shape
    psi = np.zeros((B, 2**n), dtype=np.complex128)
    psi[:, 0] = 1.0
    for q in range(n):
        th = 2.0 * U[:, q]
        half = th / 2.0
        c, s = np.cos(half), np.sin(half)
        a, b = _rot_blocks(psi, q, n)
        # RX
        a, b = c[:, None, None] * a - 1j * s[:, None, None] * b, -1j * s[:, None, None] * a + c[:, None, None] * b
        # RY
        a, b = c[:, None, None] * a - s[:, None, None] * b, s[:, None, None] * a + c[:, None, None] * b
        # RZ
        a = np.exp(-1j * half)[:, None, None] * a
        b = np.exp(1j * half)[:, None, None] * b
        psi = _rot_join(a, b, n, q)
    return psi


def feature_states(U: np.ndarray, encoding: str) -> np.ndarray:
    if encoding == "multi":
        return multi_axis_states(U)
    if encoding not in ENCODING_PAULIS:
        raise ValueError(encoding)
    return fast_states(U, ENCODING_PAULIS[encoding], reps=1)


# ---------------------------------------------------------------------------
# Trainable ansatz and head
# ---------------------------------------------------------------------------
def _ry(psi, q: int, theta, n: int):
    _ensure_torch()
    B = psi.shape[0]
    v = psi.reshape(B, 2 ** (n - q - 1), 2, 2**q)
    a, b = v[:, :, 0, :], v[:, :, 1, :]
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    out = torch.empty_like(v)
    out[:, :, 0, :] = c * a - s * b
    out[:, :, 1, :] = s * a + c * b
    return out.reshape(B, 2**n)


def _rz(psi, q: int, theta, n: int):
    _ensure_torch()
    B = psi.shape[0]
    v = psi.reshape(B, 2 ** (n - q - 1), 2, 2**q)
    phase = torch.exp(1j * theta / 2)
    out = torch.empty_like(v)
    out[:, :, 0, :] = v[:, :, 0, :] / phase
    out[:, :, 1, :] = v[:, :, 1, :] * phase
    return out.reshape(B, 2**n)


def _cnot(psi, control: int, target: int, n: int):
    _ensure_torch()
    idx = torch.arange(2**n, device=psi.device)
    flipped = idx ^ (1 << target)
    src = torch.where(((idx >> control) & 1).bool(), flipped, idx)
    return psi[:, src]


def two_local(psi: torch.Tensor, theta: torch.Tensor, n: int) -> torch.Tensor:
    """Qiskit TwoLocal parameter order: per layer, all RY then all RZ."""
    for layer in range(2):
        base = layer * 2 * n
        for q in range(n):
            psi = _ry(psi, q, theta[base + q], n)
        for q in range(n):
            psi = _rz(psi, q, theta[base + n + q], n)
        if layer == 0:
            for q in range(n - 1):
                psi = _cnot(psi, q, q + 1, n)
    return psi


def _prob(block):
    return block.real.square().sum(dim=(1, 2)) + block.imag.square().sum(dim=(1, 2))


def z_expectations(psi, n: int):
    _ensure_torch()
    B = psi.shape[0]
    cols = []
    for q in range(n):
        v = psi.reshape(B, 2 ** (n - q - 1), 2, 2**q)
        cols.append(_prob(v[:, :, 0, :]) - _prob(v[:, :, 1, :]))
    return torch.stack(cols, dim=1)


class CircuitHead:
    """Ansatz plus linear head. ``psi0`` is the feature-map state, detached."""

    def __init__(self, psi0: np.ndarray, n: int, seed: int):
        _ensure_torch()
        g = torch.Generator().manual_seed(seed)
        self.psi0 = torch.tensor(psi0, dtype=torch.complex128)
        self.n = n
        self.theta = torch.randn(n_ansatz_params(n), generator=g, dtype=torch.float64) * 0.1
        self.theta.requires_grad_(True)
        self.w = torch.randn(n, generator=g, dtype=torch.float64) * 0.1
        self.w.requires_grad_(True)
        self.b = torch.zeros((), dtype=torch.float64, requires_grad=True)

    def clone_from(self, theta, w, b) -> "CircuitHead":
        out = self.__class__.__new__(self.__class__)
        out.psi0, out.n = self.psi0, self.n
        extra = getattr(self, "_clone_extra", ())
        out._clone_extra = extra
        for name in extra:
            setattr(out, name, getattr(self, name))
        out.theta = theta.detach().clone().requires_grad_(True)
        out.w = w.detach().clone().requires_grad_(True)
        out.b = b.detach().clone().requires_grad_(True)
        return out

    def parameters(self):
        return (self.theta, self.w, self.b)

    def logits(self, rows: torch.Tensor) -> torch.Tensor:
        z = z_expectations(two_local(self.psi0[rows], self.theta, self.n), self.n)
        return z @ self.w + self.b


def pack(head: CircuitHead) -> np.ndarray:
    return np.concatenate([head.theta.detach().numpy(), head.w.detach().numpy(), [head.b.detach().item()]])


def unpack(head: CircuitHead, x: np.ndarray) -> None:
    _ensure_torch()
    n = head.n
    head.theta = torch.tensor(x[: n_ansatz_params(n)], dtype=torch.float64, requires_grad=True)
    head.w = torch.tensor(x[n_ansatz_params(n): n_ansatz_params(n) + n], dtype=torch.float64, requires_grad=True)
    head.b = torch.tensor(x[-1], dtype=torch.float64, requires_grad=True)


def _loss(head: CircuitHead, rows, y, w_pos: float):
    _ensure_torch()
    logit = head.logits(rows).clamp(-30, 30)
    weight = torch.where(y > 0.5, logit.new_tensor(w_pos), logit.new_tensor(1.0))
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logit, y, weight=weight)
    penalty = head.theta.square().sum() + head.w.square().sum() + head.b.square()
    return bce + L2 * penalty


def _predict(head: CircuitHead, rows: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(head.logits(rows)).numpy()


def _macro_f1(head: CircuitHead, rows: torch.Tensor, y: np.ndarray) -> float:
    pred = (_predict(head, rows) >= 0.5).astype(int)
    return float(f1_score(y, pred, average="macro", zero_division=0))


def _positive_weight(y: np.ndarray) -> float:
    return float((y == 0).sum() / max(1, (y == 1).sum()))


# ---------------------------------------------------------------------------
# Optimizers
# ---------------------------------------------------------------------------
def _fit_adam(head: CircuitHead, y: np.ndarray, train_rows: np.ndarray, val_rows: np.ndarray,
              seed: int) -> tuple[CircuitHead, int]:
    y_t = torch.tensor(y[train_rows], dtype=torch.float64)
    w_pos = _positive_weight(y[train_rows])
    opt = torch.optim.Adam(head.parameters(), lr=ADAM_LR)
    rng = np.random.default_rng(seed)
    best_score, best_epoch, best = -np.inf, 0, head.clone_from(*head.parameters())
    best_score = _macro_f1(head, torch.tensor(val_rows), y[val_rows])
    for epoch in range(1, ADAM_EPOCHS + 1):
        order = rng.permutation(len(train_rows))
        for start in range(0, len(order), ADAM_BATCH):
            batch = torch.tensor(train_rows[order[start:start + ADAM_BATCH]])
            opt.zero_grad()
            _loss(head, batch, y_t[order[start:start + ADAM_BATCH]], w_pos).backward()
            opt.step()
        score = _macro_f1(head, torch.tensor(val_rows), y[val_rows])
        if score > best_score:
            best_score, best_epoch = score, epoch
            best = head.clone_from(*head.parameters())
    return best, best_epoch


def _fit_slsqp(head: CircuitHead, y: np.ndarray, train_rows: np.ndarray, val_rows: np.ndarray) -> tuple[CircuitHead, int]:
    from scipy.optimize import minimize

    y_t = torch.tensor(y[train_rows], dtype=torch.float64)
    rows = torch.tensor(train_rows)
    w_pos = _positive_weight(y[train_rows])
    val = torch.tensor(val_rows)

    def objective(x, with_grad: bool):
        unpack(head, x)
        loss = _loss(head, rows, y_t, w_pos)
        if not with_grad:
            return float(loss.detach())
        grads = torch.autograd.grad(loss, head.parameters())
        return np.concatenate([g.detach().numpy().ravel() for g in grads])

    seen = [pack(head)]

    def callback(xk):
        seen.append(np.array(xk, dtype=float))

    minimize(lambda x: objective(x, False), pack(head), jac=lambda x: objective(x, True),
             method="SLSQP", callback=callback, options={"maxiter": SLSQP_ITERS, "ftol": 1e-12, "disp": False})
    scores = []
    for x in seen:
        unpack(head, x)
        scores.append(_macro_f1(head, val, y[val_rows]))
    best_step = int(np.argmax(scores))
    unpack(head, seen[best_step])
    return head.clone_from(*head.parameters()), best_step


def _replay(head: CircuitHead, y: np.ndarray, rows: np.ndarray, optimizer: str, steps: int, seed: int) -> CircuitHead:
    """Refit from the same initialization for exactly ``steps`` iterates."""
    if optimizer == "adam":
        if steps == 0:
            return head
        y_t = torch.tensor(y[rows], dtype=torch.float64)
        w_pos = _positive_weight(y[rows])
        opt = torch.optim.Adam(head.parameters(), lr=ADAM_LR)
        rng = np.random.default_rng(seed)
        idx = np.arange(len(rows))
        for _ in range(steps):
            order = rng.permutation(len(idx))
            for start in range(0, len(order), ADAM_BATCH):
                batch_pos = order[start:start + ADAM_BATCH]
                opt.zero_grad()
                _loss(head, torch.tensor(rows[batch_pos]), y_t[batch_pos], w_pos).backward()
                opt.step()
        return head
    from scipy.optimize import minimize

    y_t = torch.tensor(y[rows], dtype=torch.float64)
    row_t = torch.tensor(rows)
    w_pos = _positive_weight(y[rows])

    def objective(x, with_grad: bool):
        unpack(head, x)
        loss = _loss(head, row_t, y_t, w_pos)
        if not with_grad:
            return float(loss.detach())
        grads = torch.autograd.grad(loss, head.parameters())
        return np.concatenate([g.detach().numpy().ravel() for g in grads])

    if steps == 0:
        return head
    minimize(lambda x: objective(x, False), pack(head), jac=lambda x: objective(x, True),
             method="SLSQP", options={"maxiter": steps, "ftol": 1e-12, "disp": False})
    return head


def train_vqc(psi_train: np.ndarray, y_train: np.ndarray, psi_test: np.ndarray,
              inner_train: np.ndarray, inner_val: np.ndarray, optimizer: str, seed: int) -> tuple[np.ndarray, dict]:
    """Select the iterate on the inner patient fold, refit, return test probabilities."""
    head = CircuitHead(psi_train, psi_train.shape[1].bit_length() - 1, seed)
    if optimizer == "adam":
        _, steps = _fit_adam(head, y_train, inner_train, inner_val, seed)
    elif optimizer == "slsqp":
        _, steps = _fit_slsqp(head, y_train, inner_train, inner_val)
    else:
        raise ValueError(optimizer)
    n = psi_train.shape[1].bit_length() - 1
    refit = CircuitHead(psi_train, n, seed)
    refit = _replay(refit, y_train, np.arange(len(y_train)), optimizer, steps, seed)
    test_head = CircuitHead(psi_test, n, seed)
    test_head.theta = refit.theta.detach().clone().requires_grad_(False)
    test_head.w = refit.w.detach().clone().requires_grad_(False)
    test_head.b = refit.b.detach().clone().requires_grad_(False)
    proba = _predict(test_head, torch.arange(len(psi_test)))
    return proba, {"steps": int(steps), "optimizer": optimizer}


def fit_readout_logistic(psi_train: np.ndarray, y_train: np.ndarray, psi_test: np.ndarray) -> np.ndarray:
    """Classical control: logistic regression on the feature map's ⟨Z⟩ vector.

    The zero-angle TwoLocal is the identity up to the leading rotation layer, so
    the control uses the bare feature-map state instead.
    """
    z_train = _bare_z(psi_train)
    z_test = _bare_z(psi_test)
    clf = LogisticRegression(class_weight="balanced", max_iter=2000)
    clf.fit(z_train, y_train)
    return clf.predict_proba(z_test)[:, 1]


def _bare_z(psi: np.ndarray) -> np.ndarray:
    _ensure_torch()
    n = psi.shape[1].bit_length() - 1
    with torch.no_grad():
        return z_expectations(torch.tensor(psi, dtype=torch.complex128), n).numpy()
