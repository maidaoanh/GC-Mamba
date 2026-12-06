# relation types inside one modality (edge j -> i)
SELF, SAME_PAST, SAME_FUTURE, OTHER_PAST, OTHER_FUTURE = range(5)
NUM_INTRA_RELATIONS = 5


def get_relation(i, j, speakers):
    if i == j:
        return SELF
    same = speakers[i] == speakers[j]
    if j < i:
        return SAME_PAST if same else OTHER_PAST
    return SAME_FUTURE if same else OTHER_FUTURE


def num_relations(num_modalities):
    # 5 relations per modality + 1 cross relation per modality pair (18 for audio/text/video)
    return NUM_INTRA_RELATIONS * num_modalities + num_modalities * (num_modalities - 1) // 2


def pair_index(a, b, m):
    a, b = min(a, b), max(a, b)
    return sum(m - 1 - x for x in range(a)) + (b - a - 1)


def build_dialogue_graph(speakers, num_modalities, window_past=10, window_future=10):
    """
    Graph of one dialogue with N utterances and M modalities -> M*N nodes (node k*N + i).
    Intra-modal edges: window of 10 past / 10 future utterances + self loop, typed by speaker
    (same / other) and direction (past / future). Cross-modal edges link the M views of the
    same utterance.
    """
    n = len(speakers)
    src, dst, rel = [], [], []
    for k in range(num_modalities):
        for i in range(n):
            for j in range(max(0, i - window_past), min(n, i + window_future + 1)):
                src.append(k * n + j)
                dst.append(k * n + i)
                rel.append(k * NUM_INTRA_RELATIONS + get_relation(i, j, speakers))

    for a in range(num_modalities):
        for b in range(num_modalities):
            if a == b:
                continue
            r = NUM_INTRA_RELATIONS * num_modalities + pair_index(a, b, num_modalities)
            for i in range(n):
                src.append(a * n + i)
                dst.append(b * n + i)
                rel.append(r)
    return src, dst, rel


if __name__ == "__main__":
    speakers = ['F', 'M', 'F', 'F', 'M', 'F', 'M']
    src, dst, rel = build_dialogue_graph(speakers, num_modalities=3)
    print(f"{len(speakers)} utterances -> {3 * len(speakers)} nodes, {len(src)} edges, "
          f"{num_relations(3)} relation types")
    print("edges into text node of utterance 3:",
          [(s, r) for s, d, r in zip(src, dst, rel) if d == len(speakers) + 3])
    assert len(src) == 189 and len(set(rel)) == 18
