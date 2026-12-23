def get_pair_counts(ids):
    """Count how often each pair of neighbouring tokens appears."""
    counts = {}
    for pair in zip(ids, ids[1:]):      # (ids[0], ids[1]), (ids[1], ids[2]), ...
        counts[pair] = 1 + counts.get(pair,0)         
    return counts

def merge(ids, pair, new_id):
    """Replace every occurrence of `pair` in ids with new_id."""
    new_ids = []
    i = 0
    while i < len(ids):
        # Is there a match starting at position i?
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            new_ids.append(new_id)    
            i += 2                
        else:
            new_ids.append(ids[i])     
            i += 1
    return new_ids


if __name__ == "__main__":
    # --- Small tests: check you get exactly these answers ---
    print(get_pair_counts([1, 2, 3, 1, 2]))
    # expected: {(1, 2): 2, (2, 3): 1, (3, 1): 1}
    print(merge([5, 6, 6, 7, 9, 1, 6, 7], (6, 7), 99))
    # expected: [5, 6, 99, 9, 1, 99]

    # --- The real thing: 20 merges on Shakespeare ---
    with open("data/input.txt") as f:
        text = f.read()

    ids = list(text.encode("utf-8"))               # start: one token per byte
    vocab = {i: bytes([i]) for i in range(256)}    # what each token id stands for
    print(f"\nStart: {len(ids):,} tokens")

    for n in range(20):
        counts = get_pair_counts(ids)
        best = max(counts, key=counts.get)         # the most frequent pair
        new_id = 256 + n                           # new tokens start after the 256 bytes
        ids = merge(ids, best, new_id)
        vocab[new_id] = vocab[best[0]] + vocab[best[1]]
        print(f"merge {n+1:2d}: {best} -> {new_id}  {vocab[new_id]!r}")

    print(f"\nEnd: {len(ids):,} tokens")