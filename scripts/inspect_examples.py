from data.datasets import load_brown_sentences
from data.vocab import build_vocab, encode_sentences
from data.examples import iter_skipgram_examples, iter_cbow_examples


def main():
    sentences = load_brown_sentences(lowercase=True)
    print(f"Loaded {len(sentences)} sentences")

    vocab = build_vocab(sentences, min_count=5)
    encoded = encode_sentences(sentences, vocab)

    print(f"Vocab size: {vocab.size}")
    print("First sentence tokens:", sentences[0][:12])
    print("First sentence ids:   ", encoded[0][:12])

    # print(dict(sorted(vocab.counts.items(), key=lambda item: item[1])))
    c=0
    for word, counts in vocab.counts.items():
        if word.endswith("."):
            print(f"{word}: {counts}")
            c+=1
    print(c)

    sg_iter = iter_skipgram_examples(encoded[:2], window_size=2)
    cbow_iter = iter_cbow_examples(encoded[:2], window_size=2)

    print("\nFirst 10 skip-gram examples:")
    for _ in range(10):
        ex = next(sg_iter)
        print(
            vocab.decode_id(ex.center),
            "->",
            vocab.decode_id(ex.context),
        )

    print("\nFirst 5 CBOW examples:")
    for _ in range(5):
        ex = next(cbow_iter)
        ctx_tokens = [vocab.decode_id(i) for i in ex.context]
        tgt_token = vocab.decode_id(ex.target)
        print(ctx_tokens, "->", tgt_token)


if __name__ == "__main__":
    main()