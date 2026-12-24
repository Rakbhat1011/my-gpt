from bpe import get_pair_counts, merge


class BPETokenizer:
    def __init__(self):
        self.merges = {}                                   # (a, b) -> new token id
        self.vocab = {i: bytes([i]) for i in range(256)}   # token id -> bytes

    # ---------- TRAIN: learn the merges (same as Day 3, but saved) ----------
    def train(self, text, vocab_size):
        num_merges = vocab_size - 256
        ids = list(text.encode("utf-8"))

        for n in range(num_merges):
            counts = get_pair_counts(ids)
            best = max(counts, key=counts.get)
            new_id = 256 + n
            ids = merge(ids, best, new_id)

            self.merges[best] = new_id     # remember which token this pair became
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]  

            if (n + 1) % 50 == 0:
                print(f"  {n+1}/{num_merges} merges done")

    # ---------- DECODE: tokens -> text ----------
    def decode(self, ids):
        raw = b"".join(self.vocab[i] for i in ids)                # look up each id in self.vocab
        return raw.decode("utf-8", errors="replace")

    # ---------- ENCODE: text -> tokens ----------
    def encode(self, text):
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            counts = get_pair_counts(ids)
            # Of the pairs in this text, pick the one that was learned EARLIEST
            # (lowest token id). Pairs never learned get infinity, so they lose.
            pair = min(counts, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break                      # nothing left that we know how to merge
            ids = merge(ids, pair, self.merges[pair])
        return ids


if __name__ == "__main__":
    with open("data/input.txt") as f:
        text = f.read()

    tok = BPETokenizer()
    print("Training (takes 1–3 minutes)...")
    tok.train(text, vocab_size=512)        # 256 bytes + 256 merges

    # 1. Compare with the character tokenizer's 42 tokens
    sentence = "To be, or not to be, that is the question."
    ids = tok.encode(sentence)
    print(f"\n{len(sentence)} characters -> {len(ids)} tokens")
    print("Pieces:", [tok.vocab[i] for i in ids])

    # 2. Round trip on text it has seen
    sample = text[:10_000]
    assert tok.decode(tok.encode(sample)) == sample
    print("Round trip on Shakespeare passed")

    # 3. Round trip on text it has NEVER seen, including emoji and accents
    new_text = "Hello 🙂, this café is open 24/7!"
    assert tok.decode(tok.encode(new_text)) == new_text
    print(" Round trip on unseen text passed")

    # 4. The last 10 merges it learned
    print("\nLast 10 merges:")
    for i in range(502, 512):
        print(i, tok.vocab[i])
