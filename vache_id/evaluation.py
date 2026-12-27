import numpy as np

TARGET_FALSE_ACCEPTS = 0.05


def best_per_cow(similarities: np.ndarray, gallery_cows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Collapse photo similarities (queries x photos) to each cow's best photo (queries x cows)."""
    cows = np.unique(gallery_cows)
    scores = np.full((similarities.shape[0], len(cows)), -np.inf, dtype=np.float32)
    for column, cow in enumerate(cows):
        scores[:, column] = similarities[:, gallery_cows == cow].max(axis=1)
    return cows, scores


def suggest_threshold(impostor: np.ndarray, target: float = TARGET_FALSE_ACCEPTS) -> float:
    """Lowest cutoff that lets at most `target` of unknown cows through."""
    ordered = np.sort(impostor)[::-1]
    allowed = int(np.floor(target * len(ordered)))
    if allowed >= len(ordered):
        return -1.0
    return float(min(1.0, ordered[allowed] + 1e-4))


def retrieval_report(queries: np.ndarray, query_cows: np.ndarray, gallery: np.ndarray,
                     gallery_cows: np.ndarray, *, leave_one_out: bool = False) -> dict:
    """Score each query against the gallery the same way recognition does.

    `genuine` is the best similarity to the query's own cow. `impostor` is the best similarity
    to any other cow, which is what an unknown cow would score.
    """
    similarities = queries @ gallery.T
    if leave_one_out:
        np.fill_diagonal(similarities, -np.inf)
    cows, per_cow = best_per_cow(similarities, gallery_cows)
    genuine, impostor, correct, ranks, precisions = [], [], [], [], []
    for row, cow in enumerate(query_cows):
        column = int(np.searchsorted(cows, cow))
        if column == len(cows) or cows[column] != cow or not np.isfinite(per_cow[row, column]):
            continue
        true_score = float(per_cow[row, column])
        others = np.delete(per_cow[row], column)
        best_other = float(others.max()) if others.size else -1.0
        rank = 1 + int((others > true_score).sum())
        valid = np.isfinite(similarities[row])
        hits = (gallery_cows[valid] == cow)[np.argsort(-similarities[row][valid])]
        precision = np.cumsum(hits) / np.arange(1, hits.size + 1)
        precisions.append(float((precision * hits).sum() / hits.sum()))
        genuine.append(true_score)
        impostor.append(best_other)
        correct.append(rank == 1)
        ranks.append(rank)
    if not genuine:
        raise ValueError("L'évaluation demande au moins une vache avec deux photos.")
    genuine_scores, impostor_scores = np.array(genuine), np.array(impostor)
    hit, rank = np.array(correct), np.array(ranks)
    threshold = suggest_threshold(impostor_scores)
    return {
        "queries": len(genuine),
        "cows": int(len(cows)),
        "rank1": float((rank == 1).mean()),
        "rank5": float((rank <= 5).mean()),
        "mAP": float(np.mean(precisions)),
        "threshold": round(threshold, 4),
        "identification_rate": float((hit & (genuine_scores >= threshold)).mean()),
        "false_accept_rate": float((impostor_scores >= threshold).mean()),
        "genuine": np.round(genuine_scores, 4).tolist(),
        "impostor": np.round(impostor_scores, 4).tolist(),
        "correct": hit.tolist(),
    }


def with_unknown_cows(report: dict, unknown_scores: np.ndarray) -> dict:
    """Recalibrate a report on photos of cows the model and gallery have never seen."""
    threshold = suggest_threshold(unknown_scores)
    genuine, correct = np.array(report["genuine"]), np.array(report["correct"])
    named = float((correct & (genuine >= threshold)).mean())
    rejected = float((unknown_scores < threshold).mean())
    known, unknown = len(genuine), len(unknown_scores)
    return {
        **report,
        "threshold": round(threshold, 4),
        "identification_rate": named,
        "false_accept_rate": 1 - rejected,
        "unknown_queries": unknown,
        "open_set_accuracy": (named * known + rejected * unknown) / (known + unknown),
    }


def summary(report: dict) -> dict:
    keys = ("queries", "cows", "rank1", "rank5", "mAP", "threshold", "identification_rate", "false_accept_rate",
            "unknown_queries", "open_set_accuracy")
    return {key: report[key] for key in keys if key in report}
