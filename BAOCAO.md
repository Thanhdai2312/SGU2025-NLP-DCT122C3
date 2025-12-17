## Báo cáo tiến độ – Data & Evaluation Engineer

---

## 1. Tổng quan công việc đã thực hiện

- Điều chỉnh yêu cầu đồ án sang hướng dữ liệu en-de (Anh→Đức) phù hợp Multi30K.
 - Repository: https://github.com/Thanhdai2312/SGU2025-NLP-DCT122C3
- Chuẩn bị môi trường Python 3.13, cài đặt thư viện và mô hình tokenizer:
  - `pip install -r requirements.txt`
  - `spacy` models: `en_core_web_sm`, `de_core_news_sm`
  - `nltk` data: `punkt`
- Tiền xử lý dữ liệu:
  - Tokenize train/val/test cho en-de bằng spaCy, xuất các file `.lc.norm.tok.*`.
  - Xây Vocabulary cho en/de (top-10k + `<unk>`, `<pad>`, `<sos>`, `<eos>`), lưu dạng JSON.
- Thiết kế DataLoader & collate_fn đáp ứng LSTM Encoder-Decoder:
  - Pad theo `pad_idx`, sort theo độ dài giảm dần, thêm `<sos>/<eos>` cho target.
- Chuẩn bị công cụ đánh giá BLEU (NLTK) cho tập test.
- Viết nhật ký, lệnh đã chạy, và hướng dẫn trong `CACBUOCCANLAM.md`.

---

## 2. Cấu trúc mã và vị trí file liên quan

- `src/data.py`: 
  - `TranslationDataset`: đọc dữ liệu đã tokenize.
  - `collate_fn_en_de(...)`: chuyển token→id, pad, sort, thêm `<sos>/<eos>`, trả về `src_batch`, `src_lengths`, `tgt_batch`, `tgt_lengths`.
- `src/eval.py`:
  - `compute_bleu(references, hypotheses)`: tính BLEU trung bình với NLTK + smoothing.
- `scripts/task2-tokenize.py`:
  - Tokenize en-de bằng spaCy cho `train/val/test`, xuất `.lc.norm.tok.*`.
- `scripts/build_vocab.py`:
  - Xây vocab en/de từ tokenized train/val, giới hạn 10k, thêm special tokens, xuất `vocab.en.json`, `vocab.de.json`.

---

## 3. Đầu ra dữ liệu đã có

- Thư mục tokenize: `dataset/data/task1/tok/`
  - `train.lc.norm.tok.en`, `train.lc.norm.tok.de`
  - `val.lc.norm.tok.en`, `val.lc.norm.tok.de`
  - `test_2018_flickr.lc.norm.tok.en`, `test_2018_flickr.lc.norm.tok.de`
- Thư mục vocab: `dataset/data/task1/vocab/`
  - `vocab.en.json` (bao gồm `itos`, `stoi`, `pad_idx`, `sos_idx`, `eos_idx`, `unk_idx`)
  - `vocab.de.json`

---

## 4. Cách tích hợp với phần còn lại (Model & Training Engineer)

- Đầu vào model (Encoder-Decoder LSTM) từ `collate_fn_en_de`:
  - `src_batch`: Tensor `LongTensor` kích thước `[batch, src_len]` (đã pad), dùng với `pack_padded_sequence`.
  - `src_lengths`: độ dài thực tế của nguồn (đã sort giảm dần).
  - `tgt_batch`: Tensor `[batch, tgt_len]` có `<sos>` ở đầu và `<eos>` cuối.
  - `tgt_lengths`: độ dài thực tế của đích.
- Chỉ số cần chia sẻ:
  - `pad_idx`, `sos_idx`, `eos_idx`, `unk_idx` lấy từ `vocab.*.json`.
- Sau khi Model & Training Engineer hiện thực `translate(sentence: str) -> str`:
  - Data & Evaluation Engineer sẽ gọi đánh giá BLEU bằng `src/eval.py` trên tập test.
  - Xuất 5–10 ví dụ dịch tốt/xấu, phân loại lỗi (OOV, dài, ngữ pháp), đề xuất cải tiến.

---

## 5. Hướng dẫn chạy nhanh (Windows, cmd.exe)

- Cài môi trường:
```cmd
C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe -m pip install -r c:\XLNNTN\requirements.txt
C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe -m spacy download en_core_web_sm
C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe -m spacy download de_core_news_sm
C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe -c "import nltk; nltk.download('punkt')"
```

- Tokenize en-de:
```cmd
C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe scripts\task2-tokenize.py ^
  --train_en dataset\data\task1\raw\train.en\train.en ^
  --train_de dataset\data\task1\raw\train.de\train.de ^
  --val_en dataset\data\task1\raw\val.en\val.en ^
  --val_de dataset\data\task1\raw\val.de\val.de ^
  --test_en dataset\data\task1\raw\test_2018_flickr.en\test_2018_flickr.en ^
  --test_de dataset\data\task1\raw\test_2018_flickr.de\test_2018_flickr.de ^
  --out_dir dataset\data\task1\tok
```

- Xây Vocabulary:
```cmd
C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe scripts\build_vocab.py ^
  --src_files dataset\data\task1\tok\train.lc.norm.tok.en dataset\data\task1\tok\val.lc.norm.tok.en ^
  --tgt_files dataset\data\task1\tok\train.lc.norm.tok.de dataset\data\task1\tok\val.lc.norm.tok.de ^
  --out_dir dataset\data\task1\vocab ^
  --max_size 10000
```

---

## 6. Kế hoạch tiếp theo khi có mô hình (Model & Training Engineer)

- Nhận checkpoint tốt nhất `best_model.pth` và API `translate`.
- Chạy đánh giá BLEU trên tập test, ghi kết quả vào báo cáo.
- Thu thập ví dụ lỗi, phân loại và viết phần phân tích lỗi.
- Chuẩn bị biểu đồ loss (Train/Val) từ log huấn luyện của Bạn B, đưa vào PDF.

---

## 7. Ghi chú

- Mọi hướng dẫn chi tiết, nhật ký lệnh và các quyết định kỹ thuật của Data & Evaluation Engineer đều được ghi tại `CACBUOCCANLAM.md`.
- Tất cả công việc tuân thủ yêu cầu “không dùng thư viện seq2seq có sẵn”, chỉ dùng tiện ích tokenize và BLEU.
 
