import os
from typing import List, Tuple, Dict

import torch
from torch.nn.utils.rnn import pad_sequence


SPECIAL_TOKENS = {
    "unk": "<unk>",
    "pad": "<pad>",
    "sos": "<sos>",
    "eos": "<eos>",
}


def load_vocab(vocab_path: str) -> Dict[str, int]:
    import json
    with open(vocab_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["stoi"]


def tokens_to_ids(tokens: List[str], stoi: Dict[str, int], unk_token: str = SPECIAL_TOKENS["unk"]) -> List[int]:
    unk_id = stoi.get(unk_token)
    return [stoi.get(tok, unk_id) for tok in tokens]


def collate_fn_en_de(batch: List[Tuple[List[str], List[str]]], src_stoi: Dict[str, int], tgt_stoi: Dict[str, int],
                     pad_token: str = SPECIAL_TOKENS["pad"], sos_token: str = SPECIAL_TOKENS["sos"],
                     eos_token: str = SPECIAL_TOKENS["eos"]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    src_pad_id = src_stoi[pad_token]
    tgt_pad_id = tgt_stoi[pad_token]

    src_ids = []
    tgt_ids = []

    for src_tokens, tgt_tokens in batch:
        src_seq = tokens_to_ids(src_tokens, src_stoi)
        tgt_seq = [tgt_stoi[sos_token]] + tokens_to_ids(tgt_tokens, tgt_stoi) + [tgt_stoi[eos_token]]
        src_ids.append(torch.tensor(src_seq, dtype=torch.long))
        tgt_ids.append(torch.tensor(tgt_seq, dtype=torch.long))

    src_lengths = torch.tensor([len(x) for x in src_ids], dtype=torch.long)
    tgt_lengths = torch.tensor([len(x) for x in tgt_ids], dtype=torch.long)

    # sort by src length desc
    sorted_indices = torch.argsort(src_lengths, descending=True)
    src_ids = [src_ids[i] for i in sorted_indices]
    tgt_ids = [tgt_ids[i] for i in sorted_indices]
    src_lengths = src_lengths[sorted_indices]
    tgt_lengths = tgt_lengths[sorted_indices]

    src_batch = pad_sequence(src_ids, batch_first=True, padding_value=src_pad_id)
    tgt_batch = pad_sequence(tgt_ids, batch_first=True, padding_value=tgt_pad_id)

    return src_batch, src_lengths, tgt_batch, tgt_lengths


class TranslationDataset(torch.utils.data.Dataset):
    def __init__(self, src_tok_path: str, tgt_tok_path: str):
        self.src = self._read_lines(src_tok_path)
        self.tgt = self._read_lines(tgt_tok_path)
        assert len(self.src) == len(self.tgt), "Nguồn và đích phải cùng số dòng"

    @staticmethod
    def _read_lines(path: str) -> List[List[str]]:
        data = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                toks = line.strip().split()
                if toks:
                    data.append(toks)
        return data

    def __len__(self):
        return len(self.src)

    def __getitem__(self, idx: int) -> Tuple[List[str], List[str]]:
        return self.src[idx], self.tgt[idx]
