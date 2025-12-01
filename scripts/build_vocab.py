import os
import json
from collections import Counter
from typing import List

SPECIAL_TOKENS = ["<unk>", "<pad>", "<sos>", "<eos>"]


def read_tokenized(path: str) -> List[List[str]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            toks = line.strip().split()
            if toks:
                data.append(toks)
    return data


def build_vocab_from_files(files: List[str], max_size: int = 10000) -> dict:
    counter = Counter()
    for p in files:
        for toks in read_tokenized(p):
            counter.update(toks)
    itos = SPECIAL_TOKENS + [w for w, _ in counter.most_common(max_size)]
    stoi = {w: i for i, w in enumerate(itos)}
    return {"itos": itos, "stoi": stoi, "specials": SPECIAL_TOKENS,
            "pad_idx": stoi["<pad>"], "sos_idx": stoi["<sos>"], "eos_idx": stoi["<eos>"], "unk_idx": stoi["<unk>"]}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Xây vocabulary từ các file tokenize")
    parser.add_argument("--src_files", nargs="+", help="Danh sách file tokenize nguồn (.tok.en)")
    parser.add_argument("--tgt_files", nargs="+", help="Danh sách file tokenize đích (.tok.de)")
    parser.add_argument("--out_dir", required=True, help="Thư mục output vocab")
    parser.add_argument("--max_size", type=int, default=10000, help="Giới hạn kích thước vocab")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    src_vocab = build_vocab_from_files(args.src_files, args.max_size)
    tgt_vocab = build_vocab_from_files(args.tgt_files, args.max_size)

    with open(os.path.join(args.out_dir, "vocab.en.json"), "w", encoding="utf-8") as f:
        json.dump(src_vocab, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, "vocab.de.json"), "w", encoding="utf-8") as f:
        json.dump(tgt_vocab, f, ensure_ascii=False, indent=2)

    print("Đã tạo vocab tại", args.out_dir)


if __name__ == "__main__":
    main()
