import os
import json
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data import TranslationDataset, collate_fn_en_de, load_vocab, SPECIAL_TOKENS
from src.models.seq2seq import Encoder, Decoder, Seq2Seq


def load_full_vocab(vocab_path: str) -> Dict:
    with open(vocab_path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_model(
    src_vocab: Dict,
    tgt_vocab: Dict,
    emb_dim: int = 300,
    hid_dim: int = 512,
    n_layers: int = 2,
    dropout: float = 0.3,
    device: torch.device = torch.device("cpu"),
):
    enc = Encoder(
        input_dim=len(src_vocab["itos"]),
        emb_dim=emb_dim,
        hid_dim=hid_dim,
        n_layers=n_layers,
        dropout=dropout,
        pad_idx=src_vocab["pad_idx"],
    )
    dec = Decoder(
        output_dim=len(tgt_vocab["itos"]),
        emb_dim=emb_dim,
        hid_dim=hid_dim,
        n_layers=n_layers,
        dropout=dropout,
        pad_idx=tgt_vocab["pad_idx"],
    )
    model = Seq2Seq(
        encoder=enc,
        decoder=dec,
        device=device,
        sos_idx=tgt_vocab["sos_idx"],
        eos_idx=tgt_vocab["eos_idx"],
        pad_idx=tgt_vocab["pad_idx"],
    ).to(device)
    return model


def train_one_epoch(model, loader, optimizer, criterion, device, teacher_forcing_ratio: float = 0.5):
    model.train()
    total_loss = 0.0
    for src, src_len, tgt, _ in loader:
        src = src.to(device)
        src_len = src_len.to(device)
        tgt = tgt.to(device)

        optimizer.zero_grad()
        outputs = model(src, src_len, tgt, teacher_forcing_ratio=teacher_forcing_ratio)  # (B, T-1, V)
        # shift target to exclude <sos>
        tgt_gold = tgt[:, 1:]  # (B, T-1)
        loss = criterion(outputs.reshape(-1, outputs.size(-1)), tgt_gold.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    for src, src_len, tgt, _ in loader:
        src = src.to(device)
        src_len = src_len.to(device)
        tgt = tgt.to(device)
        outputs = model(src, src_len, tgt, teacher_forcing_ratio=0.0)
        tgt_gold = tgt[:, 1:]
        loss = criterion(outputs.reshape(-1, outputs.size(-1)), tgt_gold.reshape(-1))
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Train Seq2Seq LSTM on Multi30K en-de (tokenized)")
    parser.add_argument("--train_en", required=True)
    parser.add_argument("--train_de", required=True)
    parser.add_argument("--val_en", required=True)
    parser.add_argument("--val_de", required=True)
    parser.add_argument("--vocab_en", required=True)
    parser.add_argument("--vocab_de", required=True)
    parser.add_argument("--save_dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--emb_dim", type=int, default=300)
    parser.add_argument("--hid_dim", type=int, default=512)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--teacher_forcing", type=float, default=0.5)
    parser.add_argument("--early_stop_patience", type=int, default=3)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load vocabs
    src_vocab = load_full_vocab(args.vocab_en)
    tgt_vocab = load_full_vocab(args.vocab_de)
    src_stoi = src_vocab["stoi"]
    tgt_stoi = tgt_vocab["stoi"]

    # Data
    train_ds = TranslationDataset(args.train_en, args.train_de)
    val_ds = TranslationDataset(args.val_en, args.val_de)

    collate = lambda batch: collate_fn_en_de(batch, src_stoi=src_stoi, tgt_stoi=tgt_stoi)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate
    )

    # Model & Optim
    model = make_model(
        src_vocab=src_vocab,
        tgt_vocab=tgt_vocab,
        emb_dim=args.emb_dim,
        hid_dim=args.hid_dim,
        n_layers=args.n_layers,
        dropout=args.dropout,
        device=device,
    )

    criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab["pad_idx"])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)

    os.makedirs(args.save_dir, exist_ok=True)
    best_val = float("inf")
    patience_left = args.early_stop_patience
    best_path = os.path.join(args.save_dir, "best_model.pth")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, args.teacher_forcing)
        val_loss = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            patience_left = args.early_stop_patience
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": {
                        "emb_dim": args.emb_dim,
                        "hid_dim": args.hid_dim,
                        "n_layers": args.n_layers,
                        "dropout": args.dropout,
                        "src_vocab_size": len(src_vocab["itos"]),
                        "tgt_vocab_size": len(tgt_vocab["itos"]),
                        "sos_idx": tgt_vocab["sos_idx"],
                        "eos_idx": tgt_vocab["eos_idx"],
                        "pad_idx": tgt_vocab["pad_idx"],
                    },
                    "vocab_paths": {"en": args.vocab_en, "de": args.vocab_de},
                },
                best_path,
            )
            print(f"Saved best model -> {best_path}")
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("Early stopping triggered.")
                break


if __name__ == "__main__":
    main()
