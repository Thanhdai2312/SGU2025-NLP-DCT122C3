import os
from typing import Iterable

import spacy


def load_tokenizers():
    en_nlp = spacy.load("en_core_web_sm")
    de_nlp = spacy.load("de_core_news_sm")
    return en_nlp, de_nlp


def tokenize_file(in_path: str, out_path: str, nlp) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(in_path, "r", encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            doc = nlp(line.strip())
            toks = [t.text.lower() for t in doc if t.text.strip()]
            fout.write(" ".join(toks) + "\n")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Tokenize en-de bằng spaCy, lưu .tok.*")
    parser.add_argument("--train_en", required=True)
    parser.add_argument("--train_de", required=True)
    parser.add_argument("--val_en", required=True)
    parser.add_argument("--val_de", required=True)
    parser.add_argument("--test_en", required=True)
    parser.add_argument("--test_de", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    en_nlp, de_nlp = load_tokenizers()

    tokenize_file(args.train_en, os.path.join(args.out_dir, "train.lc.norm.tok.en"), en_nlp)
    tokenize_file(args.train_de, os.path.join(args.out_dir, "train.lc.norm.tok.de"), de_nlp)
    tokenize_file(args.val_en, os.path.join(args.out_dir, "val.lc.norm.tok.en"), en_nlp)
    tokenize_file(args.val_de, os.path.join(args.out_dir, "val.lc.norm.tok.de"), de_nlp)
    tokenize_file(args.test_en, os.path.join(args.out_dir, "test_2018_flickr.lc.norm.tok.en"), en_nlp)
    tokenize_file(args.test_de, os.path.join(args.out_dir, "test_2018_flickr.lc.norm.tok.de"), de_nlp)

    print("Đã tokenize và lưu vào", args.out_dir)


if __name__ == "__main__":
    main()
