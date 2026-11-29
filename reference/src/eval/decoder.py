"""사전 등록한 해독기와 군집 부트스트랩 (D92·사용자 지시).

- 형태: **로지스틱 회귀**(경보 확률·방향 확률). 회로마다 **자기 출력으로 따로** 적합한다.
- 적합 데이터는 **dev만** 쓴다 (CLAUDE.md 규칙 11: test 분할은 열지 않는다).
- 라벨은 오라클에서 오므로 이 모듈은 `src/eval/` 안에 둔다 (규칙 3의 경계).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def fit_logistic(features: Sequence[Sequence[float]] | np.ndarray,
                 labels: Sequence[float] | np.ndarray, *, seed: int = 0,
                 steps: int = 4000, learning_rate: float = 0.05,
                 l2: float = 1e-3) -> dict[str, Any]:
    """로지스틱 회귀 적합 (numpy만 쓴다, 결정적).

    특징은 평균 0·표준편차 1로 표준화해 적합하고, 그 통계도 모형에 담는다.
    """
    X = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=float).ravel()
    if X.ndim == 1:
        X = X[:, None]
    if len(np.unique(y)) < 2:
        raise ValueError("라벨이 한 종류다 - 해독기를 적합할 수 없다")
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-9] = 1.0
    Z = (X - mean) / std
    rng = np.random.default_rng(int(seed))
    w = rng.normal(0.0, 0.01, Z.shape[1])
    b = 0.0
    n = len(y)
    for _ in range(int(steps)):
        p = _sigmoid(Z @ w + b)
        grad_w = Z.T @ (p - y) / n + l2 * w
        grad_b = float(np.sum(p - y) / n)
        w -= learning_rate * grad_w
        b -= learning_rate * grad_b
    return {"form": "logistic", "weights": w.tolist(), "bias": float(b),
            "mean": mean.tolist(), "std": std.tolist(),
            "n_features": int(Z.shape[1]), "n_samples": int(n), "seed": int(seed),
            "l2": float(l2), "steps": int(steps)}


def predict_proba(model: dict[str, Any], features) -> np.ndarray:
    X = np.asarray(features, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    Z = (X - np.asarray(model["mean"])) / np.asarray(model["std"])
    return _sigmoid(Z @ np.asarray(model["weights"]) + float(model["bias"]))


def predict(model: dict[str, Any], features) -> np.ndarray:
    return (predict_proba(model, features) >= 0.5).astype(float)


def accuracy(model: dict[str, Any], features, labels) -> float:
    y = np.asarray(labels, dtype=float).ravel()
    return float(np.mean(predict(model, features) == y))


def group_folds(groups, k: int = 5, seed: int = 0) -> list[tuple[list[int], list[int]]]:
    """군집(그룹)을 쪼개지 않는 k겹 분할. `learned` 기준선과 같은 방식이다.

    그룹 수가 k보다 적으면 그룹 수만큼의 겹을 만든다. 모든 표본은 정확히 한 번
    시험 쪽에 들어간다.
    """
    keys = list(dict.fromkeys(str(g) for g in groups))
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(keys))
    n_folds = min(int(k), len(keys))
    if n_folds <= 1:
        raise ValueError("군집이 하나뿐이면 군집 교차검증을 할 수 없다")
    buckets: list[set[str]] = [set() for _ in range(n_folds)]
    for position, index in enumerate(order):
        buckets[position % n_folds].add(keys[index])

    labels = [str(g) for g in groups]
    folds = []
    for bucket in buckets:
        test_idx = [i for i, g in enumerate(labels) if g in bucket]
        train_idx = [i for i, g in enumerate(labels) if g not in bucket]
        folds.append((train_idx, test_idx))
    return folds


def group_cv_accuracy(features, labels, groups, *, k: int = 5, seed: int = 0,
                      **fit_kwargs) -> float:
    """군집 교차검증 정확도 (D117).

    적합 정확도만 적으면 고차원 입력의 과대적합이 보이지 않는다. 같은 형태·같은
    적합 절차로 겹마다 다시 적합한다. 한 겹의 학습 라벨이 한 종류면 그 겹은
    건너뛰고 분모에서 뺀다(실패를 0으로 만들지 않기 위해 건너뛴 수를 세는 쪽은
    호출자가 `group_cv_report`로 받는다).
    """
    report = group_cv_report(features, labels, groups, k=k, seed=seed, **fit_kwargs)
    return report["accuracy"]


def group_cv_report(features, labels, groups, *, k: int = 5, seed: int = 0,
                    **fit_kwargs) -> dict[str, Any]:
    """`group_cv_accuracy`의 상세: 겹 수·시험 표본 수·건너뛴 겹."""
    X = np.asarray(features, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    y = np.asarray(labels, dtype=float).ravel()
    folds = group_folds(groups, k=k, seed=seed)
    correct = tested = skipped = 0
    tested_indices: list[int] = []
    correct_flags: list[float] = []
    for fold, (train_idx, test_idx) in enumerate(folds):
        y_train = y[train_idx]
        if len(np.unique(y_train)) < 2 or not len(test_idx):
            skipped += 1
            continue
        model = fit_logistic(X[train_idx], y_train, seed=int(seed) + fold, **fit_kwargs)
        predicted = predict(model, X[test_idx])
        hits = (predicted == y[test_idx]).astype(float)
        correct += int(hits.sum())
        tested += len(test_idx)
        tested_indices.extend(int(i) for i in test_idx)
        correct_flags.extend(float(h) for h in hits)
    return {
        "accuracy": round(correct / tested, 4) if tested else float("nan"),
        "n_folds": len(folds),
        "n_tested": int(tested),
        "n_folds_skipped": int(skipped),
        "k": int(k),
        "seed": int(seed),
        # 구간 계산용: 시험된 표본의 색인과 맞춤 여부 (군집 부트스트랩에 쓴다)
        "tested_indices": tested_indices,
        "correct_flags": correct_flags,
    }


def cluster_bootstrap_ci(values, clusters, *, seed: int = 0, draws: int = 2000,
                         alpha: float = 0.05) -> tuple[float, float]:
    """군집 부트스트랩 95 % 구간 (군집 단위로 재표집한다).

    P-4·val과 같은 방식이다. 군집이 적으면 구간이 넓어진다.
    """
    v = np.asarray(values, dtype=float).ravel()
    c = np.asarray(clusters).ravel()
    groups = [v[c == key] for key in np.unique(c)]
    if not groups:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(int(seed))
    means = np.empty(int(draws))
    for i in range(int(draws)):
        pick = rng.integers(0, len(groups), len(groups))
        means[i] = float(np.concatenate([groups[j] for j in pick]).mean())
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return (round(lo, 4), round(hi, 4))


def rate_with_ci(successes: int, total: int, clusters=None, values=None,
                 seed: int = 0) -> dict[str, Any]:
    """비율과 구간. 군집이 주어지면 군집 부트스트랩, 아니면 Wilson을 쓴다."""
    if values is not None and clusters is not None:
        lo, hi = cluster_bootstrap_ci(values, clusters, seed=seed)
        return {"n": int(total), "k": int(successes),
                "rate": round(successes / max(1, total), 4), "ci95": [lo, hi],
                "ci_method": "cluster_bootstrap"}
    # Wilson 구간 (군집이 없을 때). F-1에서 쓴 것과 같은 식이다.
    import math

    if not total:
        lo = hi = float("nan")
    else:
        z, n, p = 1.96, float(total), successes / float(total)
        centre = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = (z / (1 + z * z / n)) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        lo, hi = max(0.0, centre - half), min(1.0, centre + half)
    return {"n": int(total), "k": int(successes),
            "rate": round(successes / max(1, total), 4),
            "ci95": [round(lo, 4), round(hi, 4)], "ci_method": "wilson"}
