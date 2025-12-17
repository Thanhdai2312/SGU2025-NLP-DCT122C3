import json
from typing import List, Dict

import torch

from src.models.seq2seq import Encoder, Decoder, Seq2Seq
from src.data import SPECIAL_TOKENS


def load_full_vocab(vocab_path: str) -> Dict:
    with open(vocab_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_model_from_checkpoint(ckpt_path: str, device: torch.device) -> (Seq2Seq, Dict, Dict):
    ckpt = torch.load(ckpt_path, map_location=device)
    src_vocab = load_full_vocab(ckpt["vocab_paths"]["en"])
    tgt_vocab = load_full_vocab(ckpt["vocab_paths"]["de"])

    enc = Encoder(
        input_dim=len(src_vocab["itos"]),
        emb_dim=ckpt["config"]["emb_dim"],
        hid_dim=ckpt["config"]["hid_dim"],
        n_layers=ckpt["config"]["n_layers"],
        dropout=ckpt["config"]["dropout"],
        pad_idx=src_vocab["pad_idx"],
    )
    dec = Decoder(
        output_dim=len(tgt_vocab["itos"]),
        emb_dim=ckpt["config"]["emb_dim"],
        hid_dim=ckpt["config"]["hid_dim"],
        n_layers=ckpt["config"]["n_layers"],
        dropout=ckpt["config"]["dropout"],
        pad_idx=tgt_vocab["pad_idx"],
    )
    model = Seq2Seq(
        enc,
        dec,
        device,
        sos_idx=tgt_vocab["sos_idx"],
        eos_idx=tgt_vocab["eos_idx"],
        pad_idx=tgt_vocab["pad_idx"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    return model, src_vocab, tgt_vocab


def tokenize_en(sentence: str) -> List[str]:
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "tagger"])  # type: ignore
        return [t.text.lower() for t in nlp(sentence.strip()) if t.text.strip()]
    except Exception:
        # fallback simple tokenize
        return sentence.strip().lower().split()


def ids_to_tokens(ids: List[int], itos: List[str], eos_idx: int) -> List[str]:
    toks = []
    for i in ids:
        if i == eos_idx:
            break
        toks.append(itos[i])
    return toks


@torch.no_grad()
def translate(sentence: str, ckpt_path: str) -> str:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_vocab, tgt_vocab = build_model_from_checkpoint(ckpt_path, device)

    tokens = tokenize_en(sentence)
    unk_id = src_vocab["stoi"][SPECIAL_TOKENS["unk"]]
    src_ids = [src_vocab["stoi"].get(tok, unk_id) for tok in tokens]
    src_tensor = torch.tensor(src_ids, dtype=torch.long, device=device).unsqueeze(0)
    src_len = torch.tensor([len(src_ids)], dtype=torch.long, device=device)

    pred_ids = model.greedy_decode(src_tensor, src_len, max_len=50).squeeze(0).tolist()
    pred_toks = ids_to_tokens(pred_ids, tgt_vocab["itos"], tgt_vocab["eos_idx"])
    return " ".join(pred_toks)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Translate an English sentence to German using trained checkpoint")
    parser.add_argument("--ckpt", required=True, help="Path to best_model.pth")
    parser.add_argument("--sentence", required=True, help="English sentence")
    args = parser.parse_args()
    print(translate(args.sentence, args.ckpt))


if __name__ == "__main__":
    main()
