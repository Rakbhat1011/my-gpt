class CharTokenizer:
    def __init__(self, text):
        # Vocabulary = every unique character in the text, sorted
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)

        # Two lookup tables (Python dictionaries):
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}   # "string to integer": 'a' -> 39
        self.itos = {i: ch for i, ch in enumerate(self.chars)}   # "integer to string": 39 -> 'a'
                                                                 

    def encode(self, text):
        # Turn a string into a list of numbers
        return [self.stoi[c] for c in text]    

    def decode(self, ids):
        # Turn a list of numbers back into a string
        return "".join([self.itos[i] for i in ids]) 


if __name__ == "__main__":
    with open("data/input.txt") as f:
        text = f.read()

    tok = CharTokenizer(text)
    print("Characters in text:", len(text))
    print("Vocabulary size:", tok.vocab_size)
    print("Vocabulary:", "".join(tok.chars))

    ids = tok.encode("hello world")
    print("Encoded:", ids)
    print("Decoded:", tok.decode(ids))

    sentence = "To be, or not to be, that is the question."
    print(f"{len(sentence)} characters -> {len(tok.encode(sentence))} tokens")

    # The most important test: encode then decode must give back the exact original
    assert tok.decode(tok.encode(text)) == text
    print("Round-trip test passed on the full text!")