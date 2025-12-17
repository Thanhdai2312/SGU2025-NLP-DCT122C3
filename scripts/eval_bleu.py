import argparse
from typing import List

from src.eval import compute_bleu
from src.inference import translate


def read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f]


def main():
    parser = argparse.ArgumentParser(description="Evaluate BLEU on tokenized test set using greedy translate")
    parser.add_argument("--ckpt", required=True, help="Path to best_model.pth")
    parser.add_argument("--test_en", required=True, help="Path to tokenized English test file (.tok.en)")
    parser.add_argument("--test_de", required=True, help="Path to tokenized German test file (.tok.de)")
    args = parser.parse_args()

    src_lines = read_lines(args.test_en)
    ref_lines = read_lines(args.test_de)
    assert len(src_lines) == len(ref_lines), "Mismatched test sizes"

    refs: List[List[str]] = []
    hyps: List[List[str]] = []

    for i, (src, ref) in enumerate(zip(src_lines, ref_lines), start=1):
        hyp = translate(src, args.ckpt)
        refs.append(ref.split())
        hyps.append(hyp.split())
        if i % 100 == 0:
            print(f"Translated {i}/{len(src_lines)}...")

    bleu = compute_bleu(refs, hyps)
    print(f"BLEU: {bleu:.4f}")


if __name__ == "__main__":
    main()
