from collections import Counter

from data.datasets import load_brown_sentences
from data.vocab import build_vocab, encode_sentences
from data.examples import iter_skipgram_examples
from data.samplers import NegativeSampler, batch_skipgram_with_negatives


def main():
    sentences = load_brown_sentences(lowercase=True)
    vocab = build_vocab(sentences, min_count=5)
    encoded = encode_sentences(sentences, vocab)

    sampler = NegativeSampler.from_vocab(vocab, exponent=0.75, seed=42)

    sg_iter = iter_skipgram_examples(encoded[:20], window_size=2, full_window_only=False)
    examples = [next(sg_iter) for _ in range(8)]

    center_ids, pos_ids, neg_ids = batch_skipgram_with_negatives(
        examples=examples,
        negative_sampler=sampler,
        num_negatives=4,
    )

    print("Centers:")
    print([vocab.decode_id(i) for i in center_ids])

    print("\nPositives:")
    print([vocab.decode_id(i) for i in pos_ids])

    print("\nNegatives:")
    for row in neg_ids:
        print([vocab.decode_id(i) for i in row])

    # Optional quick frequency sanity check
    draws = sampler.sample(10000)
    c = Counter(draws)
    top = c.most_common(10)
    print("\nMost sampled negative ids:")
    for idx, count in top:
        print(vocab.decode_id(idx), count)


if __name__ == "__main__":
    main()