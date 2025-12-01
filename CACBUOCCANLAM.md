# Kế hoạch chi tiết – Data & Evaluation Engineer

Ghi chú chung:
- Hướng dịch: en-de (Anh → Đức) theo Multi30K.
- Công cụ: Python + PyTorch (≥1.13), không dùng thư viện seq2seq có sẵn. Tokenizer dùng spaCy cho tiếng Anh/Đức.
- Trách nhiệm: xử lý dữ liệu, Vocabulary, DataLoader + collate_fn, đánh giá BLEU, phân tích lỗi. Tài liệu này là checklist và nhật ký kỹ thuật phục vụ Model & Training Engineer tích hợp mô hình.

---

## 1) Chuẩn bị môi trường

Mục tiêu: Cài đặt các thư viện cần thiết để tiền xử lý dữ liệu và đánh giá.

Thực hiện:
1. Kiểm tra/ghi chú yêu cầu tối thiểu: Python 3.9+, PyTorch ≥ 1.13.
2. Cài đặt các gói cần thiết (spaCy, nltk, torch, torchtext – dùng tiện ích tokenizer nhưng KHÔNG dùng seq2seq có sẵn):
	- Chạy các lệnh (Windows, `cmd.exe`):
	```cmd
	pip install -r requirements.txt
	python -m spacy download en_core_web_sm
	python -m spacy download de_core_news_sm
	```
3. Cấu hình NLTK cho BLEU (tải các tài nguyên cần nếu được yêu cầu):
	- Trong lần chạy đầu, nếu NLTK yêu cầu tải data, thực hiện:
	```cmd
	python -c "import nltk; nltk.download('punkt')"
	```

Trạng thái: [DONE] Đã cài requirements, spaCy en/de, NLTK punkt cho Python 3.13.

---

## 2) Kiểm tra dataset và phạm vi dữ liệu en-de

Mục tiêu: Xác nhận vị trí dữ liệu thô và file split cho en-de.

Thực hiện:
- Thư mục dữ liệu: `dataset/data/task1/raw/` có các cặp `train.en`, `train.de`, `val.en`, `val.de`, `test_2018_flickr.en`, `test_2018_flickr.de` (theo cây thư mục). Các split trong `dataset/data/task1/image_splits/` có `train.txt`, `val.txt`, và các file test.
- Đối với bài toán MT cơ bản, ta dùng:
  - Train: `train.en` ↔ `train.de`
  - Val: `val.en` ↔ `val.de`
  - Test: ưu tiên `test_2018_flickr.en` ↔ `test_2018_flickr.de` (đồng nhất theo tài liệu Multi30K)

Trạng thái: [DONE] Đã xác nhận và sử dụng các file tương ứng.

---

## 3) Tiền xử lý dữ liệu (Tokenization, làm sạch cơ bản)

Mục tiêu: Tokenize chuẩn cho tiếng Anh/Đức, đồng nhất lower-case nếu cần, loại bỏ ký tự không in.

Quyết định kỹ thuật:
- Dùng spaCy tokenizer: `en_core_web_sm` cho tiếng Anh và `de_core_news_sm` cho tiếng Đức.
- Chuẩn hóa: giữ chữ thường (lowercase) để tăng độ phủ từ vựng; loại ký tự không in; tùy chọn thay thế unicode punctuation theo script Moses nếu cần.

Luồng xử lý đề xuất:
1. Đọc từng dòng từ các file `.en` và `.de` tương ứng.
2. Tokenize bằng spaCy.
3. Chuẩn hóa: `lower()` mỗi token; loại token rỗng.
4. Lưu danh sách câu đã tokenize tạm ra các file `dataset/data/task1/tok/` (ví dụ: `train.lc.norm.tok.en`, `train.lc.norm.tok.de`, `val.lc.norm.tok.en`, `val.lc.norm.tok.de`, `test_2018_flickr.lc.norm.tok.en`, `test_2018_flickr.lc.norm.tok.de`).

Trạng thái: [DONE] Đã viết và chạy `scripts/task2-tokenize.py`, sinh `.lc.norm.tok.*` cho train/val/test tại `dataset/data/task1/tok/`.

---

## 4) Xây Vocabulary (từ điển) cho en & de

Mục tiêu: Xây từ điển từ dữ liệu train (có thể cộng thêm val), thêm token đặc biệt và giới hạn kích thước.

Quy định theo đề bài (điều chỉnh cho en-de):
- Thêm token đặc biệt: `<unk>`, `<pad>`, `<sos>`, `<eos>`.
- Giới hạn: 10.000 từ phổ biến nhất mỗi ngôn ngữ.

Luồng xử lý đề xuất:
1. Duyệt toàn bộ corpus đã tokenize của `train.en` và `train.de`.
2. Đếm tần suất token, sắp xếp theo tần suất giảm dần.
3. Lấy top-N (N=10.000) cho mỗi ngôn ngữ; thêm các special tokens ở đầu.
4. Tạo mapping: `stoi` (string→index), `itos` (index→string).
5. Lưu Vocabulary ra file JSON/TXT tại `dataset/data/task1/vocab/` (tạo mới), ví dụ: `vocab.en.json`, `vocab.de.json`.

Trạng thái: [DONE] Đã viết và chạy `scripts/build_vocab.py`, xuất `dataset/data/task1/vocab/vocab.en.json` và `vocab.de.json` (bao gồm indices special tokens).

---

## 5) Thiết kế DataLoader + collate_fn (padding, sorting, packing)

Mục tiêu: Tạo `Dataset`/`DataLoader` cho en-de, đảm bảo:
- Pad về độ dài tối đa trong batch (dùng `<pad>` index).
- Sort batch theo độ dài giảm dần để dùng `pack_padded_sequence` cho LSTM.
- Thêm `<sos>` ở đầu và `<eos>` ở cuối cho câu đích (tiếng Đức) để decoder học bước tiếp theo.

Chi tiết cần có trong `collate_fn`:
1. Chuyển token → id theo `vocab`.
2. Tính độ dài từng câu trước padding.
3. Sắp xếp batch theo độ dài giảm dần.
4. Pad chuỗi với `pad_idx`.
5. Trả về: `src_batch`, `src_lengths`, `tgt_batch`, `tgt_lengths`.

Batch size: 32–128 (khuyến nghị bắt đầu 64), `num_workers=0..2` tùy Windows.

Trạng thái: [DONE] Đã tạo `src/data.py` (TranslationDataset, collate_fn) trả về `src_batch, src_lengths, tgt_batch, tgt_lengths` sẵn sàng cho LSTM + pack_padded_sequence.

---

## 6) Đánh giá bằng BLEU

Mục tiêu: Viết hàm tính BLEU trung bình trên tập test.

Quy định theo đề bài:
- Dùng `nltk.translate.bleu_score.sentence_bleu` cho từng câu, sau đó lấy trung bình.
- Tokenization nhất quán với pipeline tokenize ở trên.

Thiết kế hàm:
- `compute_bleu(references: List[List[str]], hypotheses: List[List[str]]) -> float`
  - `references`: danh sách các câu tham chiếu (mỗi câu là list token), có thể dạng `[[ref_tokens], ...]`.
  - `hypotheses`: danh sách câu dự đoán.
  - Trả về: BLEU trung bình.

Trạng thái: [DONE] Đã tạo `src/eval.py` với `compute_bleu` (NLTK + smoothing). Sẽ gọi khi có `translate()` từ mô hình.

---

## 7) Phân tích lỗi dịch (bắt buộc)

Mục tiêu: Ghi nhận tối thiểu 5 ví dụ dịch trên tập test (hoặc câu mới), gồm trường hợp tốt và sai, sau đó phân loại lỗi và đề xuất cải tiến.

Khung nội dung phân tích:
1. Loại lỗi thường gặp:
	- OOV (từ hiếm) → sinh `<unk>`.
	- Câu dài (~>50 token) → mất thông tin do context vector cố định.
	- Sai trật tự cú pháp hoặc thiếu từ.
2. Biện pháp cải tiến:
	- Thêm attention (Luong/Bahdanau).
	- Beam search (beam=3–5) thay greedy.
	- Subword (BPE) để giảm OOV.
3. Lưu minh chứng: ảnh/chụp bảng, bảng lỗi có 3 cột: `source`, `hypothesis`, `reference`, và ghi chú loại lỗi.

Trạng thái: [PENDING] Chờ mô hình và `translate()` từ Model & Training Engineer để tạo 5–10 ví dụ đúng/sai và phân loại lỗi.

---

## 8) Yêu cầu báo cáo & sản phẩm nộp (phần Data & Evaluation)

 - Khi có mô hình: lưu `best_model.pth` (bên Model & Training), xuất biểu đồ train/val loss để đưa vào báo cáo.
 - Phần Data & Evaluation: mô tả dữ liệu, pipeline xử lý, DataLoader, BLEU, phân tích lỗi, kết luận. Phụ lục kèm `data.py`, `eval.py`, `build_vocab.py`, `task2-tokenize.py`.

Ghi chú tiến độ: [TODO] Sẽ cập nhật sau khi hoàn tất các bước xử lý và đánh giá.

---

## 9) Ghi chú triển khai và liên kết với Model & Training Engineer

- Model & Training Engineer phụ trách mô hình (Encoder/Decoder LSTM, train loop, inference). Cần thống nhất:
  - Định dạng batch (tensor shape, padding index, lengths).
  - API vào mô hình: `src_batch`, `src_lengths`, `tgt_batch`, `tgt_lengths`.
	- Giao diện hàm `translate(sentence: str) -> str` (phía Model & Training hiện thực; Data & Evaluation dùng để đánh giá BLEU).

---

## 10) Nhật ký tiến độ (tóm tắt)

- Hoàn tất thiết lập môi trường (requirements, spaCy en/de, NLTK punkt).
- Xác nhận và chuẩn hóa đường dẫn dữ liệu en-de.
- Tokenize train/val/test en-de → `dataset/data/task1/tok/*.lc.norm.tok.*`.
- Xây vocab en/de (top‑10k + specials) → `dataset/data/task1/vocab/vocab.{en,de}.json`.
- Tạo `src/data.py` (Dataset + collate_fn) và `src/eval.py` (BLEU).
- Chờ mô hình để thực hiện đánh giá BLEU và phân tích lỗi.

## 11) Lệnh đã chạy để thiết lập môi trường (ghi chú)

```cmd
C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe -m pip install -r c:\XLNNTN\requirements.txt
C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe -m spacy download en_core_web_sm
C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe -m spacy download de_core_news_sm
C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe -c "import nltk; nltk.download('punkt'); print('NLTK punkt ok')"
```

## 12) Lệnh đã chạy tiền xử lý dữ liệu (ghi chú)

```cmd
C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe scripts\task2-tokenize.py --train_en dataset\data\task1\raw\train.en\train.en --train_de dataset\data\task1\raw\train.de\train.de --val_en dataset\data\task1\raw\val.en\val.en --val_de dataset\data\task1\raw\val.de\val.de --test_en dataset\data\task1\raw\test_2018_flickr.en\test_2018_flickr.en --test_de dataset\data\task1\raw\test_2018_flickr.de\test_2018_flickr.de --out_dir dataset\data\task1\tok

C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe scripts\build_vocab.py --src_files dataset\data\task1\tok\train.lc.norm.tok.en dataset\data\task1\tok\val.lc.norm.tok.en --tgt_files dataset\data\task1\tok\train.lc.norm.tok.de dataset\data\task1\tok\val.lc.norm.tok.de --out_dir dataset\data\task1\vocab --max_size 10000
```

## 13) Phụ lục: Lệnh nhanh và cấu trúc file

Các lệnh cài đặt (Windows `cmd.exe`):
```cmd
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m spacy download de_core_news_sm
python -c "import nltk; nltk.download('punkt')"
```

Cấu trúc file mã nguồn dự kiến (bổ sung dần):
- `src/data.py` — Dataset, collate_fn, loader helpers.
- `src/eval.py` — BLEU và tiện ích đánh giá.
- `scripts/build_vocab.py` — Xây vocab từ dữ liệu tokenize.
- `scripts/task2-tokenize.py` — Tokenize en-de bằng spaCy và lưu `.tok.*`.

Kết thúc mục: Kế hoạch Data & Evaluation đã được ghi rõ; tiếp tục cập nhật khi có mô hình để chạy BLEU và phân tích lỗi.
