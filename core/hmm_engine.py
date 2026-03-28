"""
core/hmm_engine.py — Multi-timeframe HMM training and state classification.

Ported from notebook Cells 7 & 8. Each HMMEngine instance handles
one symbol across all four timeframe layers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import RobustScaler

from config import FEATURE_COLS, TIMEFRAME_LAYERS
from core.indicators import compute_indicator_score


# ============================================================
# Data classes
# ============================================================

@dataclass
class StateInfo:
    state_id: int
    mean_return: float
    volatility: float
    mean_rsi: float
    direction: int          # +1 bull, -1 bear, 0 neutral
    label: str
    count: int


@dataclass
class LayerResult:
    layer_name: str
    label: str
    weight: float
    score: float            # Blended layer score in [-1, +1]
    hmm_direction: int      # +1, -1, 0
    hmm_confidence: float   # Max state probability [0, 1]
    ind_score: float        # Indicator-only score
    state_info: dict[int, StateInfo] = field(default_factory=dict)


@dataclass
class ConsensusResult:
    symbol: str
    consensus_score: float          # Weighted score in [-1, +1]
    n_agreeing: int                 # Number of layers aligned with majority
    n_layers: int                   # Total layers evaluated
    layer_results: dict[str, LayerResult] = field(default_factory=dict)
    current_price: float = 0.0
    timestamp: Optional[pd.Timestamp] = None

    @property
    def is_long_signal(self) -> bool:
        from config import ENTRY_CONSENSUS_THRESH, MIN_LAYERS_AGREE
        return (
            self.consensus_score > ENTRY_CONSENSUS_THRESH
            and self.n_agreeing >= MIN_LAYERS_AGREE
        )

    @property
    def is_short_signal(self) -> bool:
        from config import ENTRY_CONSENSUS_THRESH, MIN_LAYERS_AGREE
        return (
            self.consensus_score < -ENTRY_CONSENSUS_THRESH
            and self.n_agreeing >= MIN_LAYERS_AGREE
        )

    @property
    def intraday_hmm_direction(self) -> int:
        lr = self.layer_results.get("intraday")
        return lr.hmm_direction if lr else 0


# ============================================================
# Core functions (stateless helpers)
# ============================================================

def apply_recency_weights(features: np.ndarray, halflife: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Oversample recent rows exponentially so the HMM training
    biases toward recent market behaviour.

    hmmlearn doesn't support sample_weight directly, so we
    repeat rows proportional to their weight instead.
    """
    n = len(features)
    decay = np.log(2) / halflife
    weights = np.exp(decay * np.arange(n))
    weights = weights / weights.sum() * n

    repeat_counts = np.maximum(np.round(weights).astype(int), 1)
    weighted = np.repeat(features, repeat_counts, axis=0)
    return weighted, weights


def train_hmm(
    df: pd.DataFrame,
    n_states: int,
    halflife: int,
    n_iter: int = 150,
) -> tuple[GaussianHMM, RobustScaler, np.ndarray, np.ndarray]:
    """
    Fit a Gaussian HMM on FEATURE_COLS with recency weighting.

    Returns:
        model     — fitted GaussianHMM
        scaler    — fitted RobustScaler
        states    — decoded state sequence (original length)
        probs     — state probability matrix (n_bars x n_states)
    """
    features = df[FEATURE_COLS].values

    scaler = RobustScaler()
    scaled = scaler.fit_transform(features)
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)

    weighted, _ = apply_recency_weights(scaled, halflife)

    model = GaussianHMM(
        n_components=n_states,
        covariance_type="full",
        n_iter=n_iter,
        random_state=42,
        tol=0.01,
    )
    model.fit(weighted)

    states = model.predict(scaled)
    probs = model.predict_proba(scaled)
    return model, scaler, states, probs


def classify_states(df: pd.DataFrame, states: np.ndarray, n_states: int) -> dict[int, StateInfo]:
    """
    Assign a directional label to each HMM state based on
    the mean log return of bars in that state.
    """
    result = {}
    for s in range(n_states):
        mask = states == s
        if mask.sum() == 0:
            result[s] = StateInfo(s, 0.0, 0.0, 50.0, 0, "Empty", 0)
            continue

        subset = df.iloc[mask]
        mean_ret = float(subset["log_return"].mean())
        vol = float(subset["log_return"].std())
        mean_rsi = float(subset["rsi"].mean())

        if mean_ret > 0.001:
            direction = 1
            label = "Strong Bull" if mean_ret > 0.003 else "Mild Bull"
        elif mean_ret < -0.001:
            direction = -1
            label = "Strong Bear" if mean_ret < -0.003 else "Mild Bear"
        else:
            direction = 0
            label = "Neutral"

        result[s] = StateInfo(
            state_id=s,
            mean_return=mean_ret,
            volatility=vol,
            mean_rsi=mean_rsi,
            direction=direction,
            label=label,
            count=int(mask.sum()),
        )
    return result


# ============================================================
# HMMEngine — per-symbol multi-timeframe analysis
# ============================================================

class HMMEngine:
    """
    Trains and maintains HMM models for all four timeframe layers
    for a single trading symbol.

    Usage:
        engine = HMMEngine("BTC/USDT")
        engine.train(multi_tf_data["BTC/USDT"])
        result = engine.consensus(target_time)
    """

    def __init__(self, symbol: str):
        self.symbol = symbol
        self._layer_data: dict[str, pd.DataFrame] = {}
        self._models: dict[str, GaussianHMM] = {}
        self._scalers: dict[str, RobustScaler] = {}
        self._state_infos: dict[str, dict[int, StateInfo]] = {}
        self._trained = False

    def train(self, layer_data: dict[str, pd.DataFrame]) -> dict[str, bool]:
        """
        Train HMM for each available layer.

        Args:
            layer_data: {layer_name: DataFrame with indicators already computed}

        Returns:
            {layer_name: converged (bool)}
        """
        results = {}
        for layer_name, cfg in TIMEFRAME_LAYERS.items():
            df = layer_data.get(layer_name)
            if df is None or len(df) < cfg["hmm_states"] * 10:
                results[layer_name] = False
                continue

            try:
                model, scaler, states, probs = train_hmm(
                    df, cfg["hmm_states"], cfg["recency_halflife"]
                )
                state_info = classify_states(df, states, cfg["hmm_states"])

                # Attach decoded signals back onto DataFrame columns
                df = df.copy()
                df["hmm_state"] = states
                df["hmm_confidence"] = probs.max(axis=1)
                df["hmm_direction"] = [state_info[s].direction for s in states]

                self._layer_data[layer_name] = df
                self._models[layer_name] = model
                self._scalers[layer_name] = scaler
                self._state_infos[layer_name] = state_info

                results[layer_name] = bool(model.monitor_.converged)

            except Exception as exc:
                results[layer_name] = False
                # Caller handles logging
                raise RuntimeError(f"HMM training failed for {self.symbol}/{layer_name}: {exc}") from exc

        self._trained = any(results.values())
        return results

    def consensus(self, target_time: pd.Timestamp) -> ConsensusResult:
        """
        Compute the weighted multi-TF consensus score at a given timestamp.

        For each layer, finds the most recent bar at or before target_time,
        blends HMM direction * confidence (60%) with indicator score (40%),
        then returns the weighted average across layers.
        """
        layer_results: dict[str, LayerResult] = {}
        weighted_score = 0.0
        total_weight = 0.0
        directions: list[int] = []
        current_price = 0.0

        for layer_name, cfg in TIMEFRAME_LAYERS.items():
            df = self._layer_data.get(layer_name)
            if df is None:
                continue

            valid = df[df.index <= target_time]
            if len(valid) == 0:
                continue

            row = valid.iloc[-1]

            if layer_name == "intraday":
                current_price = float(row["close"])

            hmm_dir = int(row.get("hmm_direction", 0))
            hmm_conf = float(row.get("hmm_confidence", 0.5))
            ind_score = compute_indicator_score(row)

            layer_score = 0.6 * (hmm_dir * hmm_conf) + 0.4 * ind_score

            layer_results[layer_name] = LayerResult(
                layer_name=layer_name,
                label=cfg["label"],
                weight=cfg["weight"],
                score=layer_score,
                hmm_direction=hmm_dir,
                hmm_confidence=hmm_conf,
                ind_score=ind_score,
                state_info=self._state_infos.get(layer_name, {}),
            )

            weighted_score += layer_score * cfg["weight"]
            total_weight += cfg["weight"]
            directions.append(int(np.sign(layer_score)))

        if total_weight > 0:
            consensus_score = weighted_score / total_weight
        else:
            consensus_score = 0.0

        majority_dir = int(np.sign(consensus_score)) if consensus_score != 0 else 0
        n_agreeing = sum(1 for d in directions if d == majority_dir)

        return ConsensusResult(
            symbol=self.symbol,
            consensus_score=consensus_score,
            n_agreeing=n_agreeing,
            n_layers=len(layer_results),
            layer_results=layer_results,
            current_price=current_price,
            timestamp=target_time,
        )

    def latest_consensus(self) -> ConsensusResult:
        """Consensus at the most recent available intraday bar."""
        intraday = self._layer_data.get("intraday")
        if intraday is None or len(intraday) == 0:
            raise RuntimeError(f"No intraday data for {self.symbol}")
        return self.consensus(intraday.index[-1])

    def get_intraday_df(self) -> Optional[pd.DataFrame]:
        return self._layer_data.get("intraday")

    @property
    def is_trained(self) -> bool:
        return self._trained
