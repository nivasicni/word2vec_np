from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


@dataclass
class Vocab:
    token_to_id: dict[str, int]
    id_to_token: list[str]
    counts: dict[str, int]
    pad_token: str = PAD_TOKEN
    unk_token: str = UNK_TOKEN

    @property
    def size(self) -> int:
        return len(self.id_to_token)

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.pad_token]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[self.unk_token]

    def encode_token(self, token: str) -> int:
        return self.token_to_id.get(token, self.unk_id)

    def decode_id(self, idx: int) -> str:
        return self.id_to_token[idx]


def build_vocab(
    sentences: Iterable[list[str]],
    min_count: int = 1,
    add_pad: bool = True,
    add_unk: bool = True,
) -> Vocab:
    counter = Counter()
    for sent in sentences:
        counter.update(sent)

    tokens = [tok for tok, c in counter.items() if c >= min_count]
    tokens.sort()

    id_to_token: list[str] = []
    if add_pad:
        id_to_token.append(PAD_TOKEN)
    if add_unk:
        id_to_token.append(UNK_TOKEN)
    id_to_token.extend(tokens)

    token_to_id = {tok: i for i, tok in enumerate(id_to_token)}
    counts = {tok: counter.get(tok, 0) for tok in id_to_token}

    return Vocab(
        token_to_id=token_to_id,
        id_to_token=id_to_token,
        counts=counts,
    )


def encode_sentences(
    sentences: Iterable[list[str]],
    vocab: Vocab,
    drop_unknown: bool = False,
) -> list[list[int]]:
    encoded: list[list[int]] = []

    for sent in sentences:
        ids = []
        for tok in sent:
            if tok in vocab.token_to_id:
                ids.append(vocab.token_to_id[tok])
            elif not drop_unknown:
                ids.append(vocab.unk_id)

        if len(ids) >= 2:
            encoded.append(ids)

    return encoded