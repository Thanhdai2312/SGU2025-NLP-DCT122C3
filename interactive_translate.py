import torch
import sys
# Import các hàm xử lý từ file inference của bạn
from src.inference import build_model_from_checkpoint, tokenize_en, ids_to_tokens
from src.data import SPECIAL_TOKENS 

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="spacy")

def start_translator():
    ckpt_path = "checkpoints/best_model.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("--- Đang khởi tạo mô hình ---")
    try:
        # Tải mô hình và từ điển
        model, src_vocab, tgt_vocab = build_model_from_checkpoint(ckpt_path, device)
        print("Sẵn sàng! Nhập câu tiếng Anh và nhấn Enter để dịch (Gõ 'q' để thoát).")
        
        while True:
            sentence = input("\n[EN]: ")
            if sentence.lower() == 'q': 
                break
            
            # Tiền xử lý
            tokens = tokenize_en(sentence)
            unk_id = src_vocab["stoi"][SPECIAL_TOKENS["unk"]]
            src_ids = [src_vocab["stoi"].get(tok, unk_id) for tok in tokens]
            
            # Chuyển thành Tensor
            src_tensor = torch.tensor(src_ids, dtype=torch.long, device=device).unsqueeze(0)
            src_len = torch.tensor([len(src_ids)], dtype=torch.long, device=device)

            # Dự đoán (Greedy Decoding)
            pred_ids = model.greedy_decode(src_tensor, src_len, max_len=50).squeeze(0).tolist()
            pred_toks = ids_to_tokens(pred_ids, tgt_vocab["itos"], tgt_vocab["eos_idx"])
            
            print(f"[DE]: {' '.join(pred_toks)}")
            
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy file checkpoint tại {ckpt_path}. Hãy kiểm tra lại thư mục checkpoints!")

if __name__ == "__main__":
    start_translator()