# README – Tóm tắt bàn giao từ Bạn A (Data & Evaluation Engineer)

Repo: https://github.com/Thanhdai2312/SGU2025-NLP-DCT122C3


## 1. Mục tiêu chung
Triển khai dịch máy Anh→Đức (en-de) với mô hình Encoder–Decoder LSTM (context vector cố định). Bạn A đã hoàn thành toàn bộ phần xử lý dữ liệu và đánh giá nền tảng để Bạn B tập trung xây mô hình huấn luyện & suy luận.

## 2. Những gì Bạn A đã chuẩn bị
| Hạng mục | Trạng thái | Mô tả |
|----------|-----------|-------|
| Môi trường | DONE | Python 3.13, cài `requirements.txt`, spaCy models `en_core_web_sm`, `de_core_news_sm`, NLTK `punkt`. |
| Tokenization | DONE | Script spaCy hóa train/val/test → lưu `.lc.norm.tok.*` trong `dataset/data/task1/tok/`. |
| Vocabulary | DONE | Top-10k mỗi ngôn ngữ + `<unk> <pad> <sos> <eos>` xuất JSON: `vocab.en.json`, `vocab.de.json`. |
| DataLoader & collate_fn | DONE | `src/data.py` tạo batch pad + sort + thêm `<sos>/<eos>` cho target. |
| BLEU | DONE | `src/eval.py` hàm `compute_bleu` (NLTK, smoothing). |
| Phân tích lỗi | PENDING | Sẽ thực hiện sau khi có hàm `translate()` và checkpoint mô hình. |

## 3. File & Thư mục quan trọng
| Đường dẫn | Vai trò |
|-----------|--------|
| `scripts/task2-tokenize.py` | Tokenize en/de train/val/test bằng spaCy. |
| `scripts/build_vocab.py` | Xây vocab en/de (top-10k + special tokens). |
| `src/data.py` | `TranslationDataset`, `collate_fn_en_de` (pad, sort, lengths). |
| `src/eval.py` | Hàm `compute_bleu` trung bình câu. |
| `dataset/data/task1/tok/` | Chứa các file tokenized `.lc.norm.tok.*`. |
| `dataset/data/task1/vocab/` | Chứa `vocab.en.json`, `vocab.de.json`. |
| `CACBUOCCANLAM.md` | Chi tiết đầy đủ kế hoạch, nhật ký và lệnh đã chạy của Bạn A. |
| `BAOCAO.md` | Bản tóm tắt chính thức phần Bạn A cho báo cáo. |

## 4. Thông tin Vocabulary cần dùng trong mô hình
Mở file JSON để lấy indices (ví dụ):
```python
import json
with open('dataset/data/task1/vocab/vocab.en.json', 'r', encoding='utf-8') as f:
	en_vocab = json.load(f)
pad_idx = en_vocab['pad_idx']
sos_idx = en_vocab['sos_idx']
eos_idx = en_vocab['eos_idx']
unk_idx = en_vocab['unk_idx']
```
Tương tự cho tiếng Đức.

## 5. Cách tạo DataLoader (ví dụ tích hợp)
```python
from src.data import TranslationDataset, collate_fn_en_de, load_vocab
import json, torch

src_stoi = load_vocab('dataset/data/task1/vocab/vocab.en.json')
tgt_stoi = load_vocab('dataset/data/task1/vocab/vocab.de.json')

train_ds = TranslationDataset(
	'dataset/data/task1/tok/train.lc.norm.tok.en',
	'dataset/data/task1/tok/train.lc.norm.tok.de'
)

def collate(batch):
	return collate_fn_en_de(batch, src_stoi, tgt_stoi)

train_loader = torch.utils.data.DataLoader(train_ds, batch_size=64, shuffle=True, collate_fn=collate)
```
`collate` trả về: `src_batch, src_lengths, tgt_batch, tgt_lengths`.

## 6. Kỳ vọng API từ phần Bạn B
Bạn B cần hiện thực:
1. Kiến trúc Encoder (Embedding → LSTM) trả về hidden cuối làm context.
2. Decoder LSTM dùng context + teacher forcing ratio 0.5.
3. Hàm `translate(sentence: str) -> str`:
   - Tokenize (spaCy en), map → ids, encode, decode greedy ≤50 bước hoặc đến `<eos>`.
4. Huấn luyện: log train/val loss, lưu `best_model.pth`.

## 7. Đánh giá BLEU sau khi có mô hình
Ví dụ khung code (chạy sau khi có `translate`):
```python
from src.eval import compute_bleu

references = []
hypotheses = []
with open('dataset/data/task1/tok/test_2018_flickr.lc.norm.tok.de', 'r', encoding='utf-8') as f_ref, \
	 open('dataset/data/task1/tok/test_2018_flickr.lc.norm.tok.en', 'r', encoding='utf-8') as f_src:
	for src_line, ref_line in zip(f_src, f_ref):
		src_sent = src_line.strip()
		hyp_sent = translate(src_sent)  # hàm từ Bạn B
		references.append(ref_line.strip().split())
		hypotheses.append(hyp_sent.split())
bleu = compute_bleu(references, hypotheses)
print('BLEU:', bleu)
```

## 8. Phân tích lỗi (sẽ làm sau huấn luyện)
Thu thập ≥5 ví dụ: câu nguồn, dự đoán, tham chiếu; gắn nhãn lỗi: OOV (`<unk>`), mất từ do context vector, trật tự cú pháp, thiếu từ. Đề xuất cải tiến: attention, beam search, BPE.

## 9. Tiếp theo
- Chờ mô hình và hàm `translate()` từ Bạn B.
- Chạy BLEU + thu thập ví dụ lỗi, cập nhật `CACBUOCCANLAM.md` & báo cáo.
- Vẽ biểu đồ train/val loss từ log của Bạn B để thêm vào báo cáo PDF.

## 10. Liên hệ tài liệu chi tiết
- Nhật ký & lệnh: xem `CACBUOCCANLAM.md`.
- Tóm tắt phần Bạn A: `BAOCAO.md`.

> Bạn B chỉ cần bám đúng các file và API mô tả ở trên để tích hợp nhanh, sau đó gửi lại `best_model.pth` + hàm `translate` cho Bạn A đánh giá.

