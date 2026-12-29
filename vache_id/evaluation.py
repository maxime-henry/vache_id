import math

import numpy as np

TARGET_FALSE_ACCEPTS = 0.05
# How sure the suggested threshold must be to name at most TARGET_FALSE_ACCEPTS of unknown cows.
CONFIDENCE = 0.9
# A cow's score is the mean of her this many most similar herd photos (her best one when she has a single photo):
# one photo of the wrong cow, such as a neighbour a census track took for her, cannot name a cow on its own.
# Recognition (server, phone) and evaluation score cows the same way, so calibrated thresholds fit.
TOP_PHOTOS = 2
# A photo whose mean similarity to the other photos of her cow falls this far below the cow's usual is shown for
# checking; on real herds such photos were mostly another cow, a cut-off or a dark view.
SUSPECT_DROP = 0.1
# Below this many photos, "usual" means little.
SUSPECT_PHOTOS = 4
# Two frames of one clip this similar show the same view: only the larger is used. A census keeps up to a dozen
# frames of a cow walking by; near-identical ones add nothing but vouch for each other in her top photos, and
# outweigh her views from other days in training.
REDUNDANT_SIMILARITY = 0.92


def group_of(photo: dict) -> str:
    """Frames of one clip (sources "<clip> · <seconds>s") form one group; any other photo is a group of its own.

    Frames a second apart look almost alike: in an evaluation they must not vouch for each other.
    """
    clip, separator, _ = photo["source"].rpartition(" · ")
    return f"{clip}@{photo.get('captured_on') or photo['created_at'][:10]}" if separator else f"#{photo['id']}"


def different_days(days: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Which pairs of photos were surely taken on different days (photos x photos). An estimated day (`known` False) is
    the latest it can be: it only differs for sure from a later known day."""
    order = np.unique(np.asarray(days, dtype=str), return_inverse=True)[1].reshape(-1)
    known = np.asarray(known, dtype=bool)
    both = known[:, None] & known[None, :] & (order[:, None] != order[None, :])
    before = ~known[:, None] & known[None, :] & (order[:, None] < order[None, :])
    return both | before | before.T


def distinct_days(photos: list[tuple[str, bool]]) -> int:
    """How many different days (day, known) pairs surely cover (see different_days)."""
    known = {day for day, sure in photos if sure}
    estimated = {day for day, sure in photos if not sure}
    if not known:
        return min(1, len(estimated))
    return len(known) + bool(estimated and min(estimated) < min(known))


def wilson(hits: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% confidence interval of a rate: with a few dozen queries, a rate alone says little."""
    if not total:
        return None
    rate = hits / total
    center = (rate + z * z / (2 * total)) / (1 + z * z / total)
    spread = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return round(max(0.0, center - spread), 4), round(min(1.0, center + spread), 4)


def _at_most(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), in log space so large herds do not underflow."""
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p)
            + (n - i) * math.log1p(-p) for i in range(k + 1)]
    top = max(logs)
    return min(1.0, math.exp(top) * sum(math.exp(value - top) for value in logs))


def best_per_cow(similarities: np.ndarray, gallery_cows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Collapse photo similarities (queries x photos) to each cow's score (queries x cows): the mean of her TOP_PHOTOS
    most similar photos, leaving out excluded (-inf) ones; -inf when none of hers can be compared."""
    cows = np.unique(gallery_cows)
    scores = np.full((similarities.shape[0], len(cows)), -np.inf, dtype=np.float32)
    for column, cow in enumerate(cows):
        top = -np.sort(-similarities[:, gallery_cows == cow], axis=1)[:, :TOP_PHOTOS]
        finite = np.isfinite(top)
        counted = finite.sum(axis=1)
        total = np.where(finite, top, 0).sum(axis=1)
        scores[:, column] = np.where(counted > 0, total / np.maximum(counted, 1), -np.inf)
    return cows, scores


def rank_cows(similarities: np.ndarray, cow_ids: np.ndarray) -> list[tuple[int, float, int]]:
    """The herd cows for one query, best first: (cow id, score as best_per_cow gives it, row of her closest photo).
    Excluded photos are -inf."""
    found: dict[int, tuple[int, list[float]]] = {}
    for row in np.argsort(-similarities, kind="stable"):
        value = float(similarities[row])
        if not np.isfinite(value):
            break
        closest, values = found.setdefault(int(cow_ids[row]), (int(row), []))
        if len(values) < TOP_PHOTOS:
            values.append(value)
    ranked = [(cow, sum(values) / len(values), closest) for cow, (closest, values) in found.items()]
    return sorted(ranked, key=lambda item: -item[1])


def suggest_threshold(impostor: np.ndarray, target: float = TARGET_FALSE_ACCEPTS,
                      confidence: float = CONFIDENCE) -> float:
    """Lowest cutoff that lets at most `target` of unknown cows through, with `confidence`.

    Out of a few dozen impostor scores, the share above a cutoff is a rough estimate: letting exactly `target` of
    them through misses the target about half the time. Fewer are allowed through, so few that even the
    unluckiest plausible rate stays within the target (with under 45 scores at 5%, none at all).
    """
    ordered = np.sort(np.asarray(impostor))[::-1]
    if not len(ordered) or target >= 1:
        return -1.0
    allowed = 0
    while allowed + 1 < len(ordered) and _at_most(allowed + 1, len(ordered), target) <= 1 - confidence:
        allowed += 1
    return float(min(1.0, ordered[allowed] + 1e-4))


def retrieval_report(queries: np.ndarray, query_cows: np.ndarray, gallery: np.ndarray,
                     gallery_cows: np.ndarray, *, leave_one_out: bool = False,
                     query_groups: np.ndarray | None = None, gallery_groups: np.ndarray | None = None,
                     own_pairs: np.ndarray | None = None) -> dict:
    """Score each query against the gallery the same way recognition does.

    `genuine` is the score of the query's own cow (see best_per_cow). `impostor` is the best score of any other cow,
    which is what an unknown cow would score. With groups (see group_of), a query
    is never compared with photos of its own group, so the frames of a clip cannot vouch for each other. `own_pairs`
    (queries x photos) further restricts which photos of its own cow a query is compared with, such as those of other
    days; other cows keep all theirs, since leaving out their closest photos would make mistakes look rarer.
    """
    similarities = queries @ gallery.T
    if leave_one_out:
        np.fill_diagonal(similarities, -np.inf)
    if query_groups is not None and gallery_groups is not None:
        similarities[np.asarray(query_groups)[:, None] == np.asarray(gallery_groups)[None, :]] = -np.inf
    if own_pairs is not None:
        similarities[(np.asarray(query_cows)[:, None] == np.asarray(gallery_cows)[None, :]) & ~own_pairs] = -np.inf
    cows, per_cow = best_per_cow(similarities, gallery_cows)
    genuine, impostor, correct, ranks, precisions = [], [], [], [], []
    checked = set()
    for row, cow in enumerate(query_cows):
        column = int(np.searchsorted(cows, cow))
        if column == len(cows) or cows[column] != cow or not np.isfinite(per_cow[row, column]):
            continue
        true_score = float(per_cow[row, column])
        others = np.delete(per_cow[row], column)
        # Other cows whose photos are all in the query's own group cannot be compared: like no other cow at all.
        others = others[np.isfinite(others)]
        best_other = float(others.max()) if others.size else -1.0
        rank = 1 + int((others > true_score).sum())
        valid = np.isfinite(similarities[row])
        hits = (gallery_cows[valid] == cow)[np.argsort(-similarities[row][valid])]
        precision = np.cumsum(hits) / np.arange(1, hits.size + 1)
        precisions.append(float((precision * hits).sum() / hits.sum()))
        checked.add(int(cow))
        genuine.append(true_score)
        impostor.append(best_other)
        correct.append(rank == 1)
        ranks.append(rank)
    if not genuine:
        raise ValueError("L'évaluation demande au moins une vache avec deux photos, prises à des moments différents : "
                         "les images d'une même vidéo ne sont jamais comparées entre elles.")
    genuine_scores, impostor_scores = np.array(genuine), np.array(impostor)
    hit, rank = np.array(correct), np.array(ranks)
    threshold = suggest_threshold(impostor_scores)
    return {
        "queries": len(genuine),
        "cows": int(len(cows)),
        "query_cows": len(checked),
        "rank1": float((rank == 1).mean()),
        "rank1_ci": wilson(int((rank == 1).sum()), len(rank)),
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


def herd_report(cow_ids: np.ndarray, vectors: np.ndarray, groups: np.ndarray,
                queries: np.ndarray | None = None, own_pairs: np.ndarray | None = None) -> dict:
    """The herd evaluated on itself: each photo (those flagged in `queries`, by default all) against every photo
    outside its group (and, for its own cow, only those in `own_pairs`, photos x photos: see retrieval_report). A tuned model's
    training photos should not be queries: it has learned them by heart."""
    queries = np.ones(len(cow_ids), dtype=bool) if queries is None else np.asarray(queries, dtype=bool)
    if len(cow_ids) and not queries.any():
        raise ValueError("Toutes les photos du troupeau ont servi à entraîner ce modèle : ajoutez-en de nouvelles "
                         "pour l'évaluer.")
    groups = np.asarray(groups)
    report = retrieval_report(vectors[queries], cow_ids[queries], vectors, cow_ids,
                              query_groups=groups[queries], gallery_groups=groups,
                              own_pairs=None if own_pairs is None else own_pairs[queries])
    sizes = dict(zip(*np.unique(groups, return_counts=True)))
    return {**report, "clip_photos": int(sum(sizes[group] > 1 for group in groups[queries])),
            "training_photos": int((~queries).sum())}


def day_reports(cow_ids: np.ndarray, vectors: np.ndarray, groups: np.ndarray, queries: np.ndarray, days: np.ndarray,
                known: np.ndarray) -> dict[str, dict | None]:
    """The herd evaluated against photos of the right cow from other days only ("other_day": what recognizing her
    tomorrow takes) and from the same day, or possibly so ("same_day": easier, same light and dirt). None when no
    photo can be checked that way."""
    apart = different_days(days, known)
    reports = {}
    for name, pairs in (("other_day", apart), ("same_day", ~apart)):
        try:
            reports[name] = herd_report(cow_ids, vectors, groups, queries, pairs)
        except ValueError:
            reports[name] = None
    return reports


def mixed_views(cow_ids: np.ndarray, vectors: np.ndarray, photo_ids: np.ndarray, groups: np.ndarray) -> list[int]:
    """Photos that fit far worse than the other views of their cow from the same clip (see group_of): a census track
    that took a neighbour for her. A photo of another day is never one: it is expected to look different, and it is
    what the herd needs most. Clips with fewer than SUSPECT_PHOTOS views of the cow are left alone."""
    groups = np.asarray(groups)
    odd = []
    for cow in np.unique(cow_ids):
        for group in np.unique(groups[cow_ids == cow]):
            rows = np.flatnonzero((cow_ids == cow) & (groups == group))
            if len(rows) < SUSPECT_PHOTOS:
                continue
            own = vectors[rows] @ vectors[rows].T
            fit = (own.sum(axis=1) - own.diagonal()) / (len(rows) - 1)
            usual = float(np.median(fit))
            odd += [int(photo_ids[row]) for row, score in zip(rows, fit) if usual - score >= SUSPECT_DROP]
    return odd


def redundant_views(cow_ids: np.ndarray, vectors: np.ndarray, photo_ids: np.ndarray, groups: np.ndarray,
                    priority: np.ndarray, skip=()) -> list[int]:
    """Frames of one clip that repeat a better view of the same cow (see REDUNDANT_SIMILARITY): views of highest
    `priority` (such as their size) are kept first, then each next one only if it differs from all those kept.
    Views of other clips or days are never compared: they bring the variety the herd needs. Photos in `skip`
    (mixed views) are neither kept nor pruned here."""
    groups, skip = np.asarray(groups), {int(photo) for photo in skip}
    priority = np.asarray(priority)
    redundant = []
    for cow in np.unique(cow_ids):
        for group in np.unique(groups[cow_ids == cow]):
            rows = [row for row in np.flatnonzero((cow_ids == cow) & (groups == group))
                    if int(photo_ids[row]) not in skip]
            kept = []
            for row in sorted(rows, key=lambda row: (-priority[row], int(photo_ids[row]))):
                if kept and float(np.max(vectors[kept] @ vectors[row])) >= REDUNDANT_SIMILARITY:
                    redundant.append(int(photo_ids[row]))
                else:
                    kept.append(row)
    return redundant


def suspects(cow_ids: np.ndarray, vectors: np.ndarray, photo_ids: np.ndarray, cow) -> list[dict]:
    """Photos that fit their cow far worse than her other photos do: another cow caught in a census track, a cut or
    dark view. Frames of one clip count too: a mixed-up track hides precisely among them."""
    rows = np.flatnonzero(cow_ids == cow)
    if len(rows) < SUSPECT_PHOTOS:
        return []
    similarities = vectors[rows] @ vectors.T
    own = similarities[:, rows]
    fit = (own.sum(axis=1) - own.diagonal()) / (len(rows) - 1)
    usual = float(np.median(fit))
    result = []
    for row, similarity, score in zip(rows, similarities, fit):
        if usual - score < SUSPECT_DROP:
            continue
        others = np.where(cow_ids == cow, -np.inf, similarity)
        closest = int(np.argmax(others)) if np.isfinite(others).any() else None
        result.append({"photo_id": int(photo_ids[row]), "fit": round(float(score), 4), "usual": round(usual, 4),
                       "closest": int(cow_ids[closest]) if closest is not None else None,
                       "closest_score": round(float(others[closest]), 4) if closest is not None else None})
    return sorted(result, key=lambda item: item["fit"])


def herd_health(cow_ids: np.ndarray, vectors: np.ndarray, groups: np.ndarray,
                photo_ids: np.ndarray | None = None) -> list[dict]:
    """Per cow, what may hold its recognition back: few photos, views all from one clip, photos that look more
    like another cow than like the cow's own photos (each photo compared only with photos outside its group), and
    photos that fit the cow far worse than her others (see suspects)."""
    groups = np.asarray(groups)
    photo_ids = np.arange(len(cow_ids)) if photo_ids is None else np.asarray(photo_ids)
    similarities = vectors @ vectors.T
    similarities[groups[:, None] == groups[None, :]] = -np.inf
    report = []
    for cow in np.unique(cow_ids):
        rows = np.flatnonzero(cow_ids == cow)
        own = cow_ids == cow
        misses: dict[int, int] = {}
        closest, closest_score = None, -np.inf
        for row in rows:
            others = np.where(own, -np.inf, similarities[row])
            column = int(np.argmax(others))
            if not np.isfinite(others[column]):
                continue
            if others[column] > closest_score:
                closest, closest_score = int(cow_ids[column]), float(others[column])
            mine = similarities[row, own].max()
            if np.isfinite(mine) and others[column] > mine:
                misses[int(cow_ids[column])] = misses.get(int(cow_ids[column]), 0) + 1
        report.append({
            "cow_id": int(cow), "photos": len(rows), "clips": len(set(groups[rows].tolist())),
            "misses": sum(misses.values()), "confused_with": max(misses, key=misses.get) if misses else None,
            "closest": closest, "closest_score": round(closest_score, 4) if closest is not None else None,
            "suspects": suspects(cow_ids, vectors, photo_ids, cow),
        })
    return report


def summary(report: dict) -> dict:
    keys = ("basis", "by_day", "queries", "cows", "query_cows", "rank1", "rank1_ci", "rank5", "mAP", "threshold",
            "identification_rate", "false_accept_rate", "unknown_queries", "open_set_accuracy", "clip_photos", "training_photos")
    return {key: report[key] for key in keys if key in report}
