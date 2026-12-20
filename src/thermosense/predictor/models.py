"""Multi-horizon thermal forecasting models with calibrated uncertainty."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from thermosense.chipsim import Floorplan
from thermosense.predictor.dataset import ThermalDataset, extract_window_features
from thermosense.scheduler import ForecastBundle

try:
    import lightgbm as lgb  # type: ignore[import-untyped]
except ImportError:
    lgb = None


class BaseForecaster(ABC):
    """Common interface for multi-horizon thermal + stress forecasters."""

    name: str = "base"

    @abstractmethod
    def fit(self, train_ds: ThermalDataset, val_ds: ThermalDataset | None = None) -> None:
        """Fit the forecaster on training data (with optional validation set)."""

    @abstractmethod
    def predict(
        self,
        x_seq: np.ndarray,
        x_flat: np.ndarray,
        current_temps: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict (pred_temps, pred_upper, pred_stress).

        pred_temps: (B, H, N)
        pred_upper: (B, H, N) calibrated ~90% upper bound
        pred_stress: (B,)
        """


def _calibrate_upper_margin(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quantile: float = 0.90,
) -> np.ndarray:
    """Compute per-horizon empirical residual quantile for upper-bound calibration."""
    residuals = y_true - y_pred  # (M, H, N)
    return np.quantile(residuals, quantile, axis=(0, 2)).astype(np.float32)  # (H,)


class PersistenceForecaster(BaseForecaster):
    """Persistence baseline: T(t+h) = T(t) with empirical uncertainty margin."""

    name = "persistence"

    def __init__(self, horizons_s: list[int] | None = None) -> None:
        self.horizons_s = horizons_s or [1, 5, 10, 30]
        self.margin = np.full(len(self.horizons_s), 2.0, dtype=np.float32)

    def fit(self, train_ds: ThermalDataset, val_ds: ThermalDataset | None = None) -> None:
        ds = val_ds if val_ds is not None else train_ds
        pred = np.repeat(ds.current_temps[:, None, :], len(self.horizons_s), axis=1)
        self.margin = np.maximum(0.5, _calibrate_upper_margin(ds.y_temps, pred, 0.90))

    def predict(
        self,
        x_seq: np.ndarray,
        x_flat: np.ndarray,
        current_temps: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pred = np.repeat(current_temps[:, None, :], len(self.horizons_s), axis=1)
        upper = pred + self.margin[None, :, None]
        stress = np.maximum(0.0, np.max(pred, axis=(1, 2)) - 55.0)
        return pred.astype(np.float32), upper.astype(np.float32), stress.astype(np.float32)


class ARXForecaster(BaseForecaster):
    """Linear/ARX ridge regression model predicting delta-T per horizon."""

    name = "arx"

    def __init__(self, horizons_s: list[int] | None = None, alpha: float = 10.0) -> None:
        self.horizons_s = horizons_s or [1, 5, 10, 30]
        self.alpha = alpha
        self.weights: np.ndarray | None = None  # (D+1, H)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.margin = np.full(len(self.horizons_s), 2.0, dtype=np.float32)

    def _design(self, x_flat: np.ndarray) -> np.ndarray:
        flat = x_flat.reshape(-1, x_flat.shape[-1])
        normed = (flat - self.mean_) / self.std_
        return np.column_stack([normed, np.ones(len(normed), dtype=np.float64)])

    def fit(self, train_ds: ThermalDataset, val_ds: ThermalDataset | None = None) -> None:
        x_raw = train_ds.x_flat.reshape(-1, train_ds.x_flat.shape[-1]).astype(np.float64)
        self.mean_ = np.mean(x_raw, axis=0)
        self.std_ = np.maximum(np.std(x_raw, axis=0), 1e-4)

        phi = self._design(train_ds.x_flat)
        # Target: delta_T = y_temps - current_temps
        delta_y = (train_ds.y_temps - train_ds.current_temps[:, None, :]).transpose(0, 2, 1)
        y_mat = delta_y.reshape(-1, len(self.horizons_s)).astype(np.float64)

        reg = self.alpha * np.eye(phi.shape[1], dtype=np.float64)
        reg[-1, -1] = 0.0
        self.weights = np.linalg.solve(phi.T @ phi + reg, phi.T @ y_mat)

        cal_ds = val_ds if val_ds is not None else train_ds
        p_cal, _, _ = self.predict(cal_ds.x_seq, cal_ds.x_flat, cal_ds.current_temps)
        self.margin = np.maximum(0.25, _calibrate_upper_margin(cal_ds.y_temps, p_cal, 0.90))

    def predict(
        self,
        x_seq: np.ndarray,
        x_flat: np.ndarray,
        current_temps: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.weights is not None
        b, n, _ = x_flat.shape
        phi = self._design(x_flat)
        delta_pred = (phi @ self.weights).reshape(b, n, len(self.horizons_s)).transpose(0, 2, 1)
        pred = current_temps[:, None, :] + delta_pred
        upper = pred + self.margin[None, :, None]
        stress = np.maximum(0.0, np.max(pred, axis=(1, 2)) - 55.0)
        return pred.astype(np.float32), upper.astype(np.float32), stress.astype(np.float32)


class LightGBMForecaster(BaseForecaster):
    """Per-horizon LightGBM gradient boosted trees with calibrated uncertainty."""

    name = "lightgbm"

    def __init__(
        self,
        horizons_s: list[int] | None = None,
        n_estimators: int = 200,
        max_depth: int = 6,
    ) -> None:
        self.horizons_s = horizons_s or [1, 5, 10, 30]
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.models: list[object] = []
        self.margin = np.full(len(self.horizons_s), 2.0, dtype=np.float32)

    def fit(self, train_ds: ThermalDataset, val_ds: ThermalDataset | None = None) -> None:
        if lgb is None:
            raise ImportError("lightgbm is not installed")
        x_tr = train_ds.x_flat.reshape(-1, train_ds.x_flat.shape[-1])
        delta_tr = (train_ds.y_temps - train_ds.current_temps[:, None, :]).transpose(0, 2, 1)
        y_tr = delta_tr.reshape(-1, len(self.horizons_s))

        self.models = []
        for h_idx in range(len(self.horizons_s)):
            model = lgb.LGBMRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=0.06,
                num_leaves=24,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42 + h_idx,
                n_jobs=1,
                verbose=-1,
            )
            if val_ds is not None:
                x_va = val_ds.x_flat.reshape(-1, val_ds.x_flat.shape[-1])
                y_va = (
                    (val_ds.y_temps - val_ds.current_temps[:, None, :])
                    .transpose(0, 2, 1)
                    .reshape(-1, len(self.horizons_s))[:, h_idx]
                )
                model.fit(
                    x_tr,
                    np.ascontiguousarray(y_tr[:, h_idx]),
                    eval_X=x_va,
                    eval_y=np.ascontiguousarray(y_va),
                    callbacks=[lgb.early_stopping(15, verbose=False)],
                )
            else:
                model.fit(x_tr, np.ascontiguousarray(y_tr[:, h_idx]))
            self.models.append(model)

        cal_ds = val_ds if val_ds is not None else train_ds
        p_cal, _, _ = self.predict(cal_ds.x_seq, cal_ds.x_flat, cal_ds.current_temps)
        self.margin = np.maximum(0.25, _calibrate_upper_margin(cal_ds.y_temps, p_cal, 0.90))

    def predict(
        self,
        x_seq: np.ndarray,
        x_flat: np.ndarray,
        current_temps: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b, n, _ = x_flat.shape
        x_in = x_flat.reshape(-1, x_flat.shape[-1])
        preds = [m.predict(x_in).reshape(b, n) for m in self.models]  # type: ignore[attr-defined]
        delta_pred = np.stack(preds, axis=1)
        pred = current_temps[:, None, :] + delta_pred
        upper = pred + self.margin[None, :, None]
        stress = np.maximum(0.0, np.max(pred, axis=(1, 2)) - 55.0)
        return pred.astype(np.float32), upper.astype(np.float32), stress.astype(np.float32)


class TinyThermalGRU(nn.Module):
    """Compact per-tile GRU predicting median (q50) and upper quantile (q90) delta-T."""

    def __init__(self, in_features: int = 7, hidden_dim: int = 64, num_horizons: int = 4) -> None:
        super().__init__()
        self.num_horizons = num_horizons
        self.gru = nn.GRU(in_features, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.SiLU(),
            nn.Linear(32, num_horizons * 2),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B*N, W, F)
        out, _ = self.gru(x)
        last = out[:, -1, :]
        raw = self.head(last)
        q50 = raw[:, : self.num_horizons]
        # Ensure upper quantile >= median via softplus offset
        q90 = q50 + torch.nn.functional.softplus(raw[:, self.num_horizons :])
        return q50, q90


def _pinball_loss(pred: torch.Tensor, target: torch.Tensor, q: float) -> torch.Tensor:
    err = target - pred
    return torch.mean(torch.maximum(q * err, (q - 1.0) * err))


class GRUForecaster(BaseForecaster):
    """PyTorch GRU forecaster with quantile outputs, AMP training, and early stopping."""

    name = "gru"

    def __init__(
        self,
        horizons_s: list[int] | None = None,
        hidden_dim: int = 64,
        epochs: int = 30,
        batch_size: int = 256,
        lr: float = 3e-3,
        use_amp: bool = True,
    ) -> None:
        self.horizons_s = horizons_s or [1, 5, 10, 30]
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.use_amp = use_amp and torch.cuda.is_available()
        self.net = TinyThermalGRU(7, hidden_dim, len(self.horizons_s))
        self.feat_mean = np.zeros(7, dtype=np.float32)
        self.feat_std = np.ones(7, dtype=np.float32)
        self.margin = np.zeros(len(self.horizons_s), dtype=np.float32)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def fit(self, train_ds: ThermalDataset, val_ds: ThermalDataset | None = None) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net.to(device)

        # Normalize per-feature across (M, W, N)
        self.feat_mean = np.mean(train_ds.x_seq, axis=(0, 1, 2)).astype(np.float32)
        self.feat_std = np.maximum(np.std(train_ds.x_seq, axis=(0, 1, 2)), 1e-4).astype(np.float32)

        def _prep(ds: ThermalDataset) -> tuple[torch.Tensor, torch.Tensor]:
            m, w, n, f = ds.x_seq.shape
            x_norm = ((ds.x_seq - self.feat_mean) / self.feat_std).transpose(0, 2, 1, 3)
            x_t = torch.from_numpy(x_norm.reshape(m * n, w, f))
            dy = (ds.y_temps - ds.current_temps[:, None, :]).transpose(0, 2, 1)
            y_t = torch.from_numpy(dy.reshape(m * n, len(self.horizons_s)))
            return x_t, y_t

        x_tr, y_tr = _prep(train_ds)
        tr_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(x_tr, y_tr),
            batch_size=self.batch_size,
            shuffle=True,
        )
        if val_ds is not None:
            x_va, y_va = _prep(val_ds)
            x_va, y_va = x_va.to(device), y_va.to(device)
        else:
            x_va, y_va = x_tr[:512].to(device), y_tr[:512].to(device)

        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        best_val = float("inf")
        best_state = {k: v.cpu().clone() for k, v in self.net.state_dict().items()}
        patience = 5
        no_improve = 0

        for _ in range(self.epochs):
            self.net.train()
            for bx, by in tr_loader:
                bx, by = bx.to(device), by.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    q50, q90 = self.net(bx)
                    loss = _pinball_loss(q50, by, 0.5) + _pinball_loss(q90, by, 0.90)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

            self.net.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=self.use_amp):
                vq50, vq90 = self.net(x_va)
                vloss = float(
                    (_pinball_loss(vq50, y_va, 0.5) + _pinball_loss(vq90, y_va, 0.90)).item()
                )
            if vloss < best_val - 1e-4:
                best_val = vloss
                best_state = {k: v.cpu().clone() for k, v in self.net.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        self.net.load_state_dict(best_state)
        self.net.cpu().eval()

        cal_ds = val_ds if val_ds is not None else train_ds
        _, u_cal, _ = self.predict(cal_ds.x_seq, cal_ds.x_flat, cal_ds.current_temps)
        # Conformal shift so empirical upper coverage >= 90%
        self.margin = np.maximum(0.0, _calibrate_upper_margin(cal_ds.y_temps, u_cal, 0.90))

    def predict(
        self,
        x_seq: np.ndarray,
        x_flat: np.ndarray,
        current_temps: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.net.cpu().eval()
        m, w, n, f = x_seq.shape
        x_norm = ((x_seq - self.feat_mean) / self.feat_std).transpose(0, 2, 1, 3)
        x_t = torch.from_numpy(x_norm.reshape(m * n, w, f))
        with torch.no_grad():
            q50, q90 = self.net(x_t)
        dq50 = q50.numpy().reshape(m, n, len(self.horizons_s)).transpose(0, 2, 1)
        dq90 = q90.numpy().reshape(m, n, len(self.horizons_s)).transpose(0, 2, 1)
        pred = current_temps[:, None, :] + dq50
        upper = current_temps[:, None, :] + dq90 + self.margin[None, :, None]
        stress = np.maximum(0.0, np.max(pred, axis=(1, 2)) - 55.0)
        return pred.astype(np.float32), upper.astype(np.float32), stress.astype(np.float32)

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "feat_mean": self.feat_mean,
                "feat_std": self.feat_std,
                "margin": self.margin,
                "horizons_s": self.horizons_s,
                "hidden_dim": self.hidden_dim,
            },
            path,
        )


class PhysicsResidualForecaster(BaseForecaster):
    """Rolls out a compact RC step using current power + a learned ridge residual."""

    name = "physics_residual"

    def __init__(self, horizons_s: list[int] | None = None, alpha: float = 10.0) -> None:
        self.horizons_s = horizons_s or [1, 5, 10, 30]
        self._arx = ARXForecaster(horizons_s=self.horizons_s, alpha=alpha)
        self.r_eff = 1.6
        self.c_eff = 6.0
        self.ambient = 35.0
        self.margin = np.full(len(self.horizons_s), 1.5, dtype=np.float32)

    def _rc_rollout(self, current_temps: np.ndarray, x_flat: np.ndarray) -> np.ndarray:
        # x_flat[..., 7] is p_curr, x_flat[..., 5] is nbr_curr
        p_curr = x_flat[..., 7]
        nbr_curr = x_flat[..., 5]
        t_eq = 0.65 * self.ambient + 0.35 * nbr_curr + self.r_eff * p_curr
        tau = self.r_eff * self.c_eff
        preds = []
        for h in self.horizons_s:
            decay = np.exp(-float(h) / tau)
            preds.append(t_eq + (current_temps - t_eq) * decay)
        return np.stack(preds, axis=1).astype(np.float32)

    def fit(self, train_ds: ThermalDataset, val_ds: ThermalDataset | None = None) -> None:
        # Fit residual on top of physics rollout
        phys_tr = self._rc_rollout(train_ds.current_temps, train_ds.x_flat)
        res_train = ThermalDataset(
            x_seq=train_ds.x_seq,
            x_flat=train_ds.x_flat,
            current_temps=phys_tr[:, 0, :],  # unused offset base, override below
            y_temps=train_ds.y_temps - phys_tr + phys_tr[:, 0:1, :],
            y_stress=train_ds.y_stress,
            workloads=train_ds.workloads,
            horizons_s=train_ds.horizons_s,
        )
        # Simpler: fit ARX directly on (y_temps - phys_tr) by setting current_temps=phys_tr?
        # ARX expects 2D current_temps; instead reuse _arx on zero-base targets:
        res_train.current_temps = np.zeros_like(train_ds.current_temps)
        res_train.y_temps = train_ds.y_temps - phys_tr
        self._arx.fit(res_train, None)

        cal_ds = val_ds if val_ds is not None else train_ds
        p_cal, _, _ = self.predict(cal_ds.x_seq, cal_ds.x_flat, cal_ds.current_temps)
        self.margin = np.maximum(0.25, _calibrate_upper_margin(cal_ds.y_temps, p_cal, 0.90))

    def predict(
        self,
        x_seq: np.ndarray,
        x_flat: np.ndarray,
        current_temps: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        phys = self._rc_rollout(current_temps, x_flat)
        zeros = np.zeros_like(current_temps)
        res_pred, _, _ = self._arx.predict(x_seq, x_flat, zeros)
        pred = phys + res_pred
        upper = pred + self.margin[None, :, None]
        stress = np.maximum(0.0, np.max(pred, axis=(1, 2)) - 55.0)
        return pred.astype(np.float32), upper.astype(np.float32), stress.astype(np.float32)


def make_online_forecaster(
    model: BaseForecaster,
    floorplan: Floorplan,
    horizons_s: list[int] | None = None,
    history_s: float = 10.0,
    dt_s: float = 0.05,
    sample_every_s: float = 0.5,
):
    """Wrap a BaseForecaster as a ForecasterFn for closed-loop simulation."""
    horizons = horizons_s or [1, 5, 10, 30]
    stride = max(1, int(round(sample_every_s / dt_s)))
    win_steps = max(2, int(round(history_s / sample_every_s)))
    dvfs_freqs = np.array([s.frequency_ghz for s in floorplan.dvfs_states], dtype=np.float64)

    def _forecast(
        temp_hist: np.ndarray,
        power_hist: np.ndarray,
        util_hist: np.ndarray,
        dvfs_hist: np.ndarray,
    ) -> ForecastBundle:
        t_ds = temp_hist[::stride]
        p_ds = power_hist[::stride]
        u_ds = util_hist[::stride]
        d_ds = dvfs_hist[::stride]

        if len(t_ds) < win_steps:
            pad = win_steps - len(t_ds)
            t_win = np.vstack([np.repeat(t_ds[:1], pad, axis=0), t_ds])
            p_win = np.vstack([np.repeat(p_ds[:1], pad, axis=0), p_ds])
            u_win = np.vstack([np.repeat(u_ds[:1], pad, axis=0), u_ds])
            d_win = np.vstack([np.repeat(d_ds[:1], pad, axis=0), d_ds])
        else:
            t_win = t_ds[-win_steps:]
            p_win = p_ds[-win_steps:]
            u_win = u_ds[-win_steps:]
            d_win = d_ds[-win_steps:]

        x_s, x_f = extract_window_features(
            t_win, p_win, u_win, d_win, floorplan.rows, floorplan.cols, dvfs_freqs
        )
        pred, upper, stress = model.predict(
            x_s[None, ...],
            x_f[None, ...],
            t_win[-1:].astype(np.float32),
        )
        return ForecastBundle(
            horizons_s=horizons,
            pred_temps_c=pred[0],
            pred_upper_c=upper[0],
            pred_stress_score=float(stress[0]),
        )

    return _forecast
