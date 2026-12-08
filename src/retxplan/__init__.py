"""Entity-agnostic decision tree shared by every connection.

The immediate-retransmit rule depends only on a query's features, not on the
connection it arrives on. Keeping a separate profile per connection therefore
spends the byte budget on near-duplicate trees and, worse, leaves every
connection past a small fixed-capacity table with no profile at all; those
queries all fall back to one constant answer, which collapses quality once the
number of connections grows beyond the table.

Instead every training row is pooled into one shallow decision tree. The tree
is identical for all connections, so adding connections never adds profiles,
never strands an entity without one, and the serialized size stays fixed no
matter how many connections the deployment sees.
"""

from __future__ import annotations

HEADER = b"PF2"
TREE_DEPTH = 3
MIN_LEAF = 1


def _impurity(positives, total):
    if total == 0:
        return 0.0
    p = positives / total
    q = 1.0 - p
    return 1.0 - (p * p + q * q)


def _leaf(rows):
    positives = 0
    for _feats, label in rows:
        if label:
            positives += 1
    return ("l", 1 if positives * 2 >= len(rows) else 0)


def _best_split(rows, feature_count):
    total = len(rows)
    total_pos = 0
    for _feats, label in rows:
        if label:
            total_pos += 1
    base = _impurity(total_pos, total)
    best = None
    best_gain = 0.0
    for feature in range(feature_count):
        ordered = sorted((feats[feature], 1 if label else 0) for feats, label in rows)
        left_total = 0
        left_pos = 0
        for index in range(total - 1):
            value, label = ordered[index]
            left_total += 1
            left_pos += label
            if ordered[index + 1][0] == value:
                continue
            right_total = total - left_total
            right_pos = total_pos - left_pos
            weighted = (
                left_total * _impurity(left_pos, left_total)
                + right_total * _impurity(right_pos, right_total)
            ) / total
            gain = base - weighted
            if gain > best_gain + 1e-12:
                best_gain = gain
                best = (feature, value)
    if best is None:
        return None
    feature, threshold = best
    left = [row for row in rows if row[0][feature] <= threshold]
    right = [row for row in rows if row[0][feature] > threshold]
    return feature, threshold, left, right


def _grow(rows, depth, feature_count):
    labels = {label for _feats, label in rows}
    if depth >= TREE_DEPTH or len(labels) < 2 or len(rows) < 2 * MIN_LEAF:
        return _leaf(rows)
    split = _best_split(rows, feature_count)
    if split is None:
        return _leaf(rows)
    feature, threshold, left, right = split
    return (
        "n",
        feature,
        threshold,
        _grow(left, depth + 1, feature_count),
        _grow(right, depth + 1, feature_count),
    )


def _walk(node, feats):
    while node[0] == "n":
        _tag, feature, threshold, left, right = node
        node = left if feats[feature] <= threshold else right
    return node[1]


def fit(samples):
    rows = []
    for _entity, feats, label in samples:
        rows.append((tuple(int(v) for v in feats), 1 if int(label) else 0))
    feature_count = len(rows[0][0]) if rows else 0
    tree = _grow(rows, 0, feature_count) if rows else ("l", 0)
    return {"tree": tree}


def score(model, queries):
    tree = model["tree"]
    out = []
    for _entity, feats in queries:
        out.append(_walk(tree, tuple(int(v) for v in feats)))
    return out


def _write(node, out):
    if node[0] == "l":
        out.append(0)
        out.append(node[1])
        return
    _tag, feature, threshold, left, right = node
    out.append(1)
    out.append(feature)
    out.append(threshold)
    _write(left, out)
    _write(right, out)


def _read(data, pos):
    tag = data[pos]
    if tag == 0:
        return ("l", data[pos + 1]), pos + 2
    if tag != 1:
        raise ValueError("bad profile tag")
    feature = data[pos + 1]
    threshold = data[pos + 2]
    left, pos = _read(data, pos + 3)
    right, pos = _read(data, pos)
    return ("n", feature, threshold, left, right), pos


def serialize(model):
    body = bytearray()
    body.extend(HEADER)
    _write(model["tree"], body)
    return bytes(body)


def deserialize(data):
    data = bytes(data)
    if not data.startswith(HEADER):
        raise ValueError("bad profile header")
    pos = len(HEADER)
    tree, pos = _read(data, pos)
    if pos != len(data):
        raise ValueError("trailing bytes")
    return {"tree": tree}
