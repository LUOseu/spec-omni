"""Check observed processor keys on repeated media across two audio policies."""

import json
from collections import Counter, defaultdict


def _name(value):
    return isinstance(value, str) and bool(value.strip())


def compare(reference, candidate):
    counts, namespaces = [], []
    owners, assignments = defaultdict(set), defaultdict(set)
    for arm, document in enumerate((reference, candidate)):
        if not isinstance(document, dict) or "namespace" not in document:
            raise ValueError("expected namespace and cache observation rows")
        namespace, rows = document["namespace"], document.get("rows")
        if namespace is not None and not _name(namespace):
            raise ValueError("use a nonempty namespace or null for a native control")
        if not isinstance(rows, list) or not rows:
            raise ValueError("expected nonempty cache observation rows")
        namespaces.append(namespace)
        seen = Counter()
        for row in rows:
            if not isinstance(row, dict) or not all(
                _name(row.get(k)) for k in ("audio_id", "media_hash")
            ):
                raise ValueError("expected nonempty audio_id and media_hash strings")
            clip, key = row["audio_id"], row["media_hash"]
            seen[clip] += 1
            owners[key].add((arm, clip))
            assignments[arm, clip].add(key)
        counts.append(seen)
    if namespaces[0] == namespaces[1] or counts[0] != counts[1]:
        raise ValueError("pair distinct namespaces on identical recording counts")
    aliases = sum(len(group) > 1 for group in owners.values())
    unstable = sum(len(keys) > 1 for keys in assignments.values())
    if aliases:
        verdict = "ALIASED"
    elif unstable:
        verdict = "UNSTABLE"
    elif min(counts[0].values()) < 2:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "ISOLATED"
    # Avoid echoing identifiers, which may be caller-provided names.
    return dict(
        verdict=verdict,
        recordings=len(counts[0]),
        observations=2 * sum(counts[0].values()),
        distinct_keys=len(owners),
        aliased_keys=aliases,
        unstable_assignments=unstable,
        hits="unobserved",
    )


def run(args):
    return compare(
        *(json.loads(path.read_text(encoding="utf-8")) for path in (args.reference, args.candidate))
    )
