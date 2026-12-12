"""Deterministic CPU training and selection for the joint Lahore LSTM."""

import random
from math import sqrt

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.nn import functional as F

from atmosiq.evaluation import DIRECTION, RAIN, selection_loss
from atmosiq.lstm_data import (
    FUTURE_COLUMNS,
    PRECIP,
    SEQUENCE_COLUMNS,
    PreparedHistory,
    label_batch,
)
from atmosiq.protocol import IncompleteExperiment
from atmosiq.random_forest import SPEED, UV, constrain
from atmosiq.targets import HORIZONS, OUTPUTS

CANDIDATES = {"compact": 32, "expanded": 64}
DECODER_WIDTH = 32
SEED = 20261211
THREADS = 2
BATCH_SIZE = 128
EPOCHS = 12
OPTIMIZER = {
    "lr": 0.001,
    "betas": (0.9, 0.999),
    "eps": 1e-8,
    "weight_decay": 0.01,
    "amsgrad": False,
    "foreach": False,
    "fused": False,
}
CALIBRATOR = {"solver": "lbfgs", "alpha": 1.0, "max_iter": 1000, "random_state": SEED}
OUTPUT_INDEX = {name: index for index, name in enumerate(OUTPUTS)}
VECTOR_EPSILON = 1e-6


class ForecastLSTM(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.encoder = nn.LSTM(
            len(SEQUENCE_COLUMNS), hidden, num_layers=1, batch_first=True, dtype=torch.float32
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden + len(FUTURE_COLUMNS), DECODER_WIDTH, dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(DECODER_WIDTH, len(OUTPUTS) + 1, dtype=torch.float32),
        )

    def forward(self, sequence, future):
        _, (state, _) = self.encoder(sequence)
        context = state[-1].unsqueeze(1).expand(-1, future.shape[1], -1)
        return self.decoder(torch.cat((context, future), dim=-1))


def multitask_loss(logits, targets, mask, stats):
    losses = {}
    for output, index in OUTPUT_INDEX.items():
        keep = mask[..., index]
        if not keep.any():
            continue
        y = targets[..., index][keep]
        if output == DIRECTION:
            vector = logits[..., index : index + 2][keep]
            unit = vector / vector.norm(dim=-1, keepdim=True).clamp_min(VECTOR_EPSILON)
            angle = torch.deg2rad(y)
            target = torch.stack((angle.sin(), angle.cos()), dim=-1)
            losses[output] = (1 - (unit * target).sum(dim=-1)).mean() / 2
        elif output == RAIN:
            losses[output] = F.binary_cross_entropy_with_logits(logits[..., index][keep], y)
        else:
            if output == PRECIP:
                y = y.log1p()
            scale = stats["targets"][output]
            normalized = (y - scale["mean"]) / scale["scale"]
            losses[output] = F.huber_loss(logits[..., index][keep], normalized, delta=1.0)
    loss = torch.stack(tuple(losses.values())).mean() if losses else None
    return loss, losses


def fit_candidate(hidden, data: PreparedHistory, stats, split, budget):
    random.seed(SEED)
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    model = ForecastLSTM(hidden).cpu()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "bias" in name:
                parameter.zero_()
            else:
                parameter.uniform_(-0.1, 0.1)
    optimizer = torch.optim.AdamW(model.parameters(), **OPTIMIZER)
    start, stop = data.history.index(split.start), data.history.index(split.end)
    origins = np.arange(start, stop)
    history = []
    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(origins)
        total, steps, skipped = 0.0, 0, 0
        for offset in range(0, len(order), BATCH_SIZE):
            budget.check()
            batch = order[offset : offset + BATCH_SIZE]
            y, mask = label_batch(data.history, batch, split, purge_rain=True)
            if not mask.any():
                skipped += 1
                continue
            sequence, future = data.inputs(batch, stop)
            logits = model(torch.from_numpy(sequence), torch.from_numpy(future))
            loss, parts = multitask_loss(logits, torch.from_numpy(y), torch.from_numpy(mask), stats)
            invalid = [name for name, value in parts.items() if not torch.isfinite(value)]
            if invalid or not torch.isfinite(loss):
                raise IncompleteExperiment(
                    f"nonfinite losses at epoch {epoch}, batch {offset}: {invalid}"
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if any(
                p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()
            ):
                raise IncompleteExperiment(f"nonfinite gradients at epoch {epoch}, batch {offset}")
            optimizer.step()
            total += float(loss.detach())
            steps += 1
        if not steps:
            raise IncompleteExperiment(f"no eligible fitting batches at epoch {epoch}")
        history.append({"epoch": epoch, "loss": total / steps, "steps": steps, "skipped": skipped})
    budget.check()
    return model.eval(), history


@torch.inference_mode()
def predict(model, data: PreparedHistory, split, keys, *, budget=None):
    origins = np.unique(keys.origin)
    stop = data.history.index(split.end)
    batches = []
    for offset in range(0, len(origins), BATCH_SIZE):
        if budget is not None:
            budget.check()
        sequence, future = data.inputs(origins[offset : offset + BATCH_SIZE], stop)
        batches.append(model(torch.from_numpy(sequence), torch.from_numpy(future)).numpy())
    return np.concatenate(batches)[np.searchsorted(origins, keys.origin), keys.horizon - 1]


def sigmoid(logits):
    return np.exp(-np.logaddexp(0, -logits))


def fit_calibrator(logits, targets):
    eligible = np.isfinite(targets)
    y, x = targets[eligible], logits[eligible]
    if set(y) != {0, 1} or not np.isfinite(x).all():
        raise IncompleteExperiment("rain calibration requires finite logits and both classes")
    fit = LogisticRegression(**CALIBRATOR).fit(x[:, None], y)
    if int(fit.n_iter_[0]) >= CALIBRATOR["max_iter"]:
        raise IncompleteExperiment("rain sigmoid calibration did not converge")
    return {
        "slope": float(fit.coef_[0, 0]),
        "intercept": float(fit.intercept_[0]),
        "keys": len(y),
        "positive": int(y.sum()),
    }


def decode(raw, keys, history, stats, calibrator, *, comparison):
    values, flags = {}, {}
    for output, index in OUTPUT_INDEX.items():
        if output == DIRECTION:
            decoded = raw[:, index : index + 2]
        elif output == RAIN:
            logits = raw[:, index].astype(float)
            plain = np.where(np.isfinite(logits), sigmoid(logits), np.nan)
            adjusted = np.where(
                np.isfinite(logits),
                sigmoid(logits * calibrator["slope"] + calibrator["intercept"]),
                np.nan,
            )
            decoded = adjusted if calibrator["selected"] == "sigmoid" else plain
        else:
            scale = stats["targets"][output]
            decoded = raw[:, index].astype(float) * scale["scale"] + scale["mean"]
            if output == PRECIP:
                decoded = np.expm1(decoded)
        values[output], flags[output] = constrain(
            output,
            decoded,
            night=history.night(keys.valid) if output == UV else None,
            speed=values[SPEED] if comparison and output == DIRECTION else None,
        )
    return values, flags, {"raw": plain, "sigmoid": adjusted, "selected": values[RAIN]}


def selection_scores(keys, targets, values):
    scores = {}
    for output in OUTPUTS:
        target = targets[output][keys.valid]
        predictions = values[output]
        eligible = np.isfinite(target)
        horizons = {}
        for h in HORIZONS:
            group = keys.horizon == h
            mask = group & eligible
            count = int(mask.sum())
            scored = int((mask & np.isfinite(predictions)).sum())
            if not count or count != scored:
                raise IncompleteExperiment(
                    f"{output} +{h}: {scored}/{count} finite eligible predictions"
                )
            ref, forecast = target[mask], predictions[mask]
            loss = selection_loss(output, ref, forecast)
            if not np.isfinite(loss):
                raise IncompleteExperiment(f"{output} +{h}: nonfinite selection loss")
            if output not in (RAIN, PRECIP):
                loss = sqrt(loss)
            horizons[h] = {"score": loss, "eligible": count, "scored": scored}
            if output == PRECIP:
                horizons[h]["wet"] = int((ref > 0).sum())
        scores[output] = {
            "score": float(np.mean([row["score"] for row in horizons.values()])),
            "horizons": horizons,
        }
    return scores


def rank_candidates(candidates):
    if tuple(candidates) != tuple(CANDIDATES):
        raise IncompleteExperiment("both LSTM candidates must finish in plan order")
    if any(
        scores.keys() != OUTPUTS.keys()
        or any(not np.isfinite(row["score"]) for row in scores.values())
        for scores in candidates.values()
    ):
        raise IncompleteExperiment("each LSTM candidate needs eight finite selection scores")
    ranks = {}
    for name, scores in candidates.items():
        ranks[name] = {
            output: 1
            + sum(rival[output]["score"] < scores[output]["score"] for rival in candidates.values())
            for output in OUTPUTS
        }
    totals = {name: sum(ranks[name].values()) for name in CANDIDATES}
    return min(totals, key=totals.__getitem__), ranks, totals
