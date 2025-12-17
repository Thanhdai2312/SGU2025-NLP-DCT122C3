
# LÝ THUYẾT (bám sát repo hiện tại)

Tài liệu này được viết **dựa trên những gì repo đang có** (dữ liệu en→de Multi30K đã tokenize + vocab + dataloader + BLEU) và **yêu cầu trong** `ĐỒ ÁN.md`.

Ghi chú nhỏ để thống nhất: đề bài ghi hướng dịch *Anh → Pháp*, nhưng trong repo nhóm đang triển khai theo bộ file thực tế của Multi30K là `train.en/train.de` nên chọn **Anh → Đức (en→de)**.

## Mục lục (trong file)

| Phần | Nội dung |
|---|---|
| Phần 2 | Cơ sở lý thuyết: LSTM, Encoder–Decoder/Seq2Seq, context cố định, teacher forcing, BLEU, loss & optimizer |
| Phần 3 | Phương pháp và mô hình: cách tiếp cận, kiến trúc, biểu diễn dữ liệu & vocab, chiến lược huấn luyện (không có mục “độ dài chuỗi biến thiên” theo yêu cầu) |
| Phần 4 | Hướng dẫn triển khai: chuẩn bị dữ liệu (dataloader/padding/packing), xây mô hình, huấn luyện (early stopping + checkpoint) |

---

# PHẦN 2: CƠ SỞ LÝ THUYẾT

Tài liệu này trình bày cơ sở lý thuyết phục vụ đồ án **dịch máy Anh → Đức (en→de)** trên bộ dữ liệu Multi30K. Đồ án triển khai mô hình **Encoder–Decoder dùng LSTM** theo hướng **context vector cố định** (không dùng attention bắt buộc), huấn luyện bằng **teacher forcing**, và đánh giá bằng **BLEU**.

Trong pipeline của nhóm:
- Dữ liệu đã được tokenize bằng **spaCy** và lưu ở `dataset/data/task1/tok/*.lc.norm.tok.*`.
- Vocabulary mỗi ngôn ngữ giới hạn **top-10k** và có các token đặc biệt `<unk>`, `<pad>`, `<sos>`, `<eos>` (lưu ở `dataset/data/task1/vocab/vocab.{en,de}.json`).
- Khi tạo batch, câu đích (tiếng Đức) được thêm `<sos>` ở đầu và `<eos>` ở cuối; các câu được **pad** và **sort theo độ dài giảm dần** để phù hợp `pack_padded_sequence` trong LSTM.

---

## 1. Giới thiệu LSTM, Encoder–Decoder và mô hình Seq2Seq

### 1.1. LSTM (Long Short-Term Memory)

#### a) Bài toán chuỗi trong dịch máy
Trong dịch máy, ta có:
- Chuỗi nguồn (tiếng Anh): $\mathbf{x} = (x_1, x_2, ..., x_{T_x})$
- Chuỗi đích (tiếng Đức): $\mathbf{y} = (y_1, y_2, ..., y_{T_y})$

Mục tiêu là ước lượng xác suất có điều kiện:
$$
P(\mathbf{y}\mid\mathbf{x}) = \prod_{t=1}^{T_y} P(y_t \mid y_{<t}, \mathbf{x})
$$

Các mô hình RNN/LSTM phù hợp vì có thể xử lý đầu vào có độ dài thay đổi và sinh đầu ra theo từng bước thời gian.

#### b) Vì sao cần LSTM
RNN cơ bản thường gặp vấn đề **mất/giảm gradient** khi chuỗi dài, khiến mô hình khó ghi nhớ thông tin ở xa. LSTM được đề xuất để cải thiện khả năng ghi nhớ dài hạn bằng cách đưa vào **cell state** ($c_t$) và các **cổng (gates)** điều khiển luồng thông tin.

#### c) Công thức LSTM
Tại thời điểm $t$, với input embedding $\mathbf{e}_t$ và hidden trước đó $\mathbf{h}_{t-1}$, LSTM tính:
$$
\begin{aligned}
\mathbf{i}_t &= \sigma(W_i[\mathbf{e}_t;\mathbf{h}_{t-1}] + b_i) \\
\mathbf{f}_t &= \sigma(W_f[\mathbf{e}_t;\mathbf{h}_{t-1}] + b_f) \\
\mathbf{o}_t &= \sigma(W_o[\mathbf{e}_t;\mathbf{h}_{t-1}] + b_o) \\
	ilde{\mathbf{c}}_t &= \tanh(W_c[\mathbf{e}_t;\mathbf{h}_{t-1}] + b_c) \\
\mathbf{c}_t &= \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t \\
\mathbf{h}_t &= \mathbf{o}_t \odot \tanh(\mathbf{c}_t)
\end{aligned}
$$

Trong đó:
- $\sigma$ là sigmoid, đầu ra trong $[0,1]$.
- $\odot$ là phép nhân theo phần tử.
- $\mathbf{i}_t$ (input gate) quyết định ghi thêm bao nhiêu thông tin mới.
- $\mathbf{f}_t$ (forget gate) quyết định quên bao nhiêu thông tin cũ.
- $\mathbf{o}_t$ (output gate) quyết định xuất bao nhiêu thông tin ra hidden.

Nhờ cơ chế cổng và cell state, LSTM giữ được thông tin quan trọng tốt hơn so với RNN thuần, đặc biệt trong bài toán dịch máy nơi quan hệ phụ thuộc có thể trải dài nhiều token.

---

### 1.2. Kiến trúc Encoder

Trong đồ án, **Encoder** nhận vào chuỗi token tiếng Anh, chuyển thành vector và tóm tắt toàn bộ câu nguồn.

#### a) Biểu diễn đầu vào: token → id → embedding
Pipeline dữ liệu của nhóm:
- Tokenize câu bằng spaCy → danh sách token.
- Ánh xạ token sang chỉ số theo vocab (top-10k), token ngoài vocab sẽ thành `<unk>`.
- Embedding layer biến id thành vector liên tục $\mathbf{e}_t \in \mathbb{R}^{d}$.

#### b) Xử lý độ dài khác nhau: padding và packing
Do các câu có độ dài khác nhau, khi tạo batch cần:
- **Pad** về cùng độ dài bằng `<pad>` để tạo tensor kích thước `[batch, max_len]`.
- Lưu thêm `lengths` (độ dài thật) để tránh LSTM học trên các token pad.

Trong `src/data.py`, batch được **sort theo độ dài nguồn giảm dần** để tương thích với `pack_padded_sequence(enforce_sorted=True)` (đây là kỹ thuật tiêu chuẩn khi dùng LSTM trên batch có độ dài biến thiên).

#### c) Đầu ra Encoder và context vector
Encoder LSTM cho ra:
- Chuỗi hidden states: $\mathbf{h}_1, \mathbf{h}_2, ..., \mathbf{h}_{T_x}$
- Trạng thái cuối (hidden/cell cuối cùng) của LSTM.

Với mô hình **context cố định** (không attention), ta thường lấy **trạng thái cuối** của encoder làm **context vector** đại diện cho toàn bộ câu nguồn, ký hiệu $\mathbf{c}$.

Trực giác: encoder “nén” thông tin của câu nguồn vào một vector, và decoder dựa vào vector này để sinh câu đích.

---

### 1.3. Kiến trúc Decoder

**Decoder** là một LSTM sinh câu tiếng Đức theo từng bước thời gian.

#### a) Điều kiện hóa theo nguồn (context)
Decoder cần thông tin từ câu nguồn. Với context vector cố định, cách triển khai phổ biến là:
- Dùng hidden/cell cuối của encoder để **khởi tạo** hidden/cell ban đầu của decoder.
- Hoặc kết hợp context vào input mỗi bước (tùy thiết kế). Với đồ án, cách “khởi tạo trạng thái decoder từ encoder” là đơn giản và đúng tinh thần context cố định.

#### b) Dòng chảy dữ liệu ở mỗi bước giải mã
Tại bước $t$:
1. Nhận token đầu vào $y_{t-1}$ (là `<sos>` ở bước đầu, sau đó là token thật hoặc token dự đoán)
2. Embedding: $y_{t-1} \rightarrow \mathbf{e}^{(dec)}_{t-1}$
3. Decoder LSTM cập nhật hidden: $\mathbf{h}^{(dec)}_t$
4. Lớp tuyến tính (Linear) + Softmax cho phân phối xác suất trên vocab đích:
$$
P(y_t \mid y_{<t}, \mathbf{x}) = \text{softmax}(W\mathbf{h}^{(dec)}_t + b)
$$

Kết quả là mô hình dự đoán token kế tiếp $y_t$.

---

### 1.4. Sequence-to-Sequence (Seq2Seq)

Mô hình Seq2Seq Encoder–Decoder kết hợp hai giai đoạn:

#### a) Encoding
Encoder đọc toàn bộ câu nguồn và tạo biểu diễn tóm tắt (context vector). Điều này giúp mô hình xử lý đầu vào dài-ngắn linh hoạt.

#### b) Decoding
Decoder sinh câu đích từ trái sang phải:
- Bắt đầu bằng `<sos>`.
- Dừng khi sinh `<eos>` hoặc đạt độ dài tối đa (thường đặt 50 bước để tránh vòng lặp vô hạn).

#### c) Huấn luyện và suy luận khác nhau
- **Huấn luyện**: thường dùng teacher forcing (phần 3).
- **Suy luận**: không có “đáp án đúng” để bám; decoder phải tự dùng token đã sinh trước đó (greedy decoding hoặc beam search). Trong yêu cầu đồ án, greedy decoding là tối thiểu và phù hợp.

---

## 2. Thiết lập context cố định

### a) Khái niệm
Trong Seq2Seq “cổ điển” (Sutskever et al., 2014), encoder nén toàn bộ câu nguồn vào **một vector duy nhất**. Decoder chỉ nhìn thấy vector này (thông qua trạng thái khởi tạo) khi sinh toàn bộ câu đích.

Nếu gọi $\mathbf{c}$ là context, thì decoder mô hình hóa:
$$
P(\mathbf{y}\mid\mathbf{x}) = \prod_{t=1}^{T_y} P(y_t \mid y_{<t}, \mathbf{c})
$$

### b) Ưu điểm (đúng với đồ án)
- Dễ hiện thực, ít thành phần hơn so với attention.
- Phù hợp mục tiêu “tự triển khai từ đầu” và chạy được trên CPU/GPU cơ bản.
- Với Multi30K (các câu tương đối ngắn), context cố định vẫn có thể cho kết quả chấp nhận được để minh họa đầy đủ pipeline dịch máy.

### c) Hạn chế và liên hệ phần phân tích lỗi
Nhược điểm lớn nhất: **“nút thắt cổ chai” (information bottleneck)**.
- Khi câu dài hoặc cấu trúc phức tạp, một vector duy nhất khó chứa đủ thông tin.
- Hệ quả thường gặp: dịch thiếu từ, sai quan hệ phụ thuộc xa, hoặc bỏ sót cụm quan trọng.

Điều này giải thích vì sao trong phần phân tích lỗi của báo cáo thường thấy lỗi “câu dài → mất thông tin do context vector cố định”, và các hướng cải tiến tự nhiên là: **attention**, **beam search**, **subword/BPE**.

---

## 3. Mô hình giải mã: Teacher Forcing

### a) Vấn đề khi chỉ dùng dự đoán của mô hình
Trong suy luận, decoder luôn phải dùng token đã dự đoán ở bước trước. Tuy nhiên nếu áp dụng y hệt trong huấn luyện, mô hình giai đoạn đầu (chưa học tốt) sẽ dự đoán sai liên tục, khiến input các bước sau cũng sai theo và khó học (lỗi khuếch đại).

### b) Teacher forcing là gì
Teacher forcing là kỹ thuật trong huấn luyện decoder:
- Với một xác suất $p$ (teacher forcing ratio), ta **dùng token đúng (ground truth)** ở bước trước làm đầu vào.
- Với xác suất $1-p$, ta **dùng token mô hình dự đoán**.

Trong yêu cầu đồ án và kế hoạch nhóm, teacher forcing ratio thường đặt **0.5**.

### c) Liên hệ trực tiếp với cách chuẩn bị dữ liệu của nhóm
Trong `src/data.py`, target (tiếng Đức) được tạo dạng:
- `tgt_batch = [<sos>] + y_1 ... y_{T_y} + [<eos>]`

Khi huấn luyện:
- Input cho decoder ở bước $t$ thường là `tgt_batch[:, t]` (token tại thời điểm $t$).
- Nhãn cần dự đoán là `tgt_batch[:, t+1]`.

Nói đơn giản: decoder học “nhìn token trước → đoán token sau”. `<sos>` giúp mô hình có điểm bắt đầu rõ ràng, `<eos>` giúp mô hình biết khi nào kết thúc.

### d) Exposure bias (lưu ý quan trọng)
Teacher forcing giúp học nhanh, nhưng tạo ra chênh lệch giữa huấn luyện và suy luận (huấn luyện được “gợi ý” bằng token đúng, suy luận thì không). Hiện tượng này gọi là **exposure bias**. Vì đồ án dùng greedy decoding, exposure bias có thể làm câu dịch “trôi” khi gặp một sai lầm sớm.

---

## 4. BLEU score

### a) BLEU đo cái gì
BLEU (Bilingual Evaluation Understudy) là thước đo tự động phổ biến cho dịch máy. BLEU so sánh câu dự đoán với câu tham chiếu dựa trên:
- **Độ khớp n-gram** (thường 1-gram đến 4-gram)
- **Brevity Penalty (BP)** để phạt câu dự đoán quá ngắn

Trực giác: câu dịch tốt sẽ có nhiều cụm từ/ngữ đoạn giống tham chiếu và không bị “cụt” quá mức.

### b) Công thức tổng quát
Gọi $p_n$ là precision của n-gram, và $w_n$ là trọng số (thường $w_n = 1/4$ với $n=1..4$). BLEU được tính:
$$
	ext{BLEU} = \text{BP} \cdot \exp\left(\sum_{n=1}^{4} w_n \log p_n \right)
$$

Trong đó:
$$
	ext{BP} =
\begin{cases}
1 & \text{nếu } c > r \\
\exp(1 - r/c) & \text{nếu } c \le r
\end{cases}
$$
với $c$ là độ dài câu dự đoán, $r$ là độ dài câu tham chiếu.

### c) BLEU trong repo của nhóm
Nhóm dùng `nltk.translate.bleu_score.sentence_bleu` và lấy **trung bình BLEU theo câu** (sentence-level average).

Trong [src/eval.py](src/eval.py), hàm `compute_bleu`:
- Input: `references` và `hypotheses` đã là list token (tokenization nhất quán với pipeline spaCy).
- Dùng smoothing `SmoothingFunction().method3` để tránh BLEU bằng 0 khi câu ngắn hoặc thiếu n-gram bậc cao.
- Trả về BLEU trung bình.

Lưu ý: BLEU trung bình theo câu không hoàn toàn giống BLEU corpus-level “chuẩn” (tính trên toàn bộ tập), nhưng phù hợp để đánh giá nhanh và đơn giản trong khuôn khổ đồ án.

---

## 5. Hàm Loss và Optimizer

### a) Hàm loss cho bài toán dịch máy
Mỗi bước giải mã là một bài toán phân loại nhiều lớp trên **vocab đích**. Nếu vocab tiếng Đức có kích thước $V$, decoder tại bước $t$ tạo ra vector logit $\mathbf{z}_t \in \mathbb{R}^{V}$.

Với nhãn đúng $y_t$ (id của token mục tiêu), loss phổ biến là **Cross-Entropy**:
$$
\mathcal{L}_t = -\log \left( \text{softmax}(\mathbf{z}_t)[y_t] \right)
$$

Loss toàn câu/batch là tổng (hoặc trung bình) theo thời gian và theo batch.

### b) Bỏ qua padding khi tính loss (rất quan trọng)
Vì batch có padding `<pad>`, ta **không muốn mô hình học dự đoán `<pad>`**. Do đó thường dùng:
- `nn.CrossEntropyLoss(ignore_index=pad_idx)`

Điều này đúng với yêu cầu đồ án và phù hợp với cách nhóm pad target bằng `<pad>` trong `collate_fn_en_de`.

### c) Tối ưu hóa (Optimizer)
Optimizer thường dùng cho LSTM Seq2Seq là **Adam**, vì ổn định và ít phải chỉnh tay so với SGD:
- `Adam(lr=0.001)` là cấu hình khuyến nghị trong đề bài.

Ý tưởng của Adam:
- Duy trì trung bình động bậc 1 (momentum) và bậc 2 (RMS) của gradient.
- Tự điều chỉnh learning rate theo từng tham số.

Trong đề bài, phần huấn luyện thường đi kèm **early stopping** (dừng nếu `val_loss` không giảm sau một số epoch) và lưu checkpoint mô hình tốt nhất.

---

## Tài liệu tham khảo ngắn

- I. Sutskever, O. Vinyals, Q. V. Le (2014). *Sequence to Sequence Learning with Neural Networks*.
- PyTorch Documentation: `torch.nn.LSTM`, `pack_padded_sequence`, `pad_sequence`.
- NLTK Documentation: `nltk.translate.bleu_score`.

---

# PHẦN 3: PHƯƠNG PHÁP VÀ MÔ HÌNH

Phần này mô tả cách nhóm tiếp cận bài toán dịch máy và thiết kế mô hình theo đúng yêu cầu đồ án: **tự triển khai Encoder–Decoder LSTM**, không dùng thư viện seq2seq có sẵn, đánh giá bằng BLEU.

Lưu ý: Trong mục lục có nội dung “cơ chế xử lý độ dài chuỗi biến thiên”. Theo yêu cầu của bạn, phần đó **không trình bày trong Phần 3**. Nội dung xử lý dữ liệu (padding/packing) sẽ được hướng dẫn ở **Phần 4.1** để bám đúng phần “triển khai thực nghiệm”.

## 1. Tổng quan phương pháp tiếp cận

Nhóm giải quyết bài toán dịch máy en→de theo pipeline chuẩn của Seq2Seq:

1) **Tiền xử lý & chuẩn hóa dữ liệu**
- Dữ liệu song song (Anh–Đức) được tokenize thống nhất bằng spaCy.
- Mỗi câu trở thành một chuỗi token đã tách từ (whitespace-separated tokens).

2) **Xây từ vựng (Vocabulary) và ánh xạ token → id**
- Với mỗi ngôn ngữ, lấy top-10k token phổ biến nhất.
- Token ngoài vocab được gán về `<unk>`.

3) **Huấn luyện mô hình Encoder–Decoder LSTM (context cố định)**
- Encoder đọc câu tiếng Anh và nén thông tin vào trạng thái cuối.
- Decoder sinh câu tiếng Đức từng bước, bắt đầu từ `<sos>` và kết thúc ở `<eos>`.
- Dùng **teacher forcing** để huấn luyện decoder ổn định hơn.

4) **Đánh giá**
- Sau khi có hàm suy luận `translate()`, nhóm tính BLEU trên tập test bằng `compute_bleu`.

Điểm quan trọng của cách tiếp cận này là giữ mọi thứ “đủ đơn giản” nhưng vẫn đúng bản chất dịch máy: xử lý dữ liệu chuỗi, mô hình hóa xác suất có điều kiện, và đánh giá bằng BLEU.

---

## 2. Kiến trúc mô hình

### 2.1. Mô tả theo khối (block-level)
Mô hình gồm 4 khối chính:

1) **Embedding nguồn (English Embedding)**
- Input: `src_batch` (id token) kích thước `[B, T_src]`.
- Output: embedding `[B, T_src, d_emb]`.

2) **Encoder LSTM**
- Nhận embedding nguồn, chạy LSTM theo thời gian.
- Đầu ra quan trọng nhất dùng cho mô hình context cố định là **trạng thái cuối** của encoder (hidden/cell cuối).

3) **Decoder LSTM**
- Khởi tạo hidden/cell từ encoder.
- Nhận token vào theo từng bước (đầu tiên là `<sos>`).
- Cho ra hidden decoder ở mỗi bước.

4) **Projection + Softmax**
- Dùng Linear để chiếu từ hidden decoder sang không gian vocab đích.
- Softmax tạo phân phối xác suất cho token kế tiếp.

### 2.2. Dòng dữ liệu (data flow) khi huấn luyện
Để huấn luyện, ta cần mô hình dự đoán “token kế tiếp”:
- Input decoder tại bước $t$: token $y_{t}$ (từ ground truth hoặc dự đoán).
- Nhãn cần dự đoán: $y_{t+1}$.

Vì `tgt_batch` đã được tạo dạng `[<sos>] + y_1..y_{T_y} + [<eos>]`, nên:
- Chuỗi input cho decoder chính là `tgt_batch[:, :-1]`.
- Chuỗi nhãn là `tgt_batch[:, 1:]`.

Decoder tạo logits cho từng bước, logits có dạng `[B, T_tgt-1, V_tgt]`.

### 2.3. Dòng dữ liệu khi suy luận (inference)
Khi suy luận, không có ground truth:
- Bước 1: đưa `<sos>` vào decoder.
- Mỗi bước tiếp theo: lấy token có xác suất cao nhất (greedy) làm input kế tiếp.
- Dừng khi gặp `<eos>` hoặc đạt `max_len` (thường 50).

---

## 3. Biểu diễn dữ liệu và xây dựng từ vựng

### 3.1. Tokenization và chuẩn hóa
Đồ án sử dụng tokenize bằng spaCy cho cả tiếng Anh và tiếng Đức để đảm bảo:
- Tách từ ổn định.
- Cách tách token đồng nhất giữa train/val/test.

Dữ liệu tokenized đã được lưu thành các file `.lc.norm.tok.*` trong `dataset/data/task1/tok/`. Mỗi dòng là một câu, token cách nhau bởi khoảng trắng.

### 3.2. Từ vựng (Vocabulary) và token đặc biệt
Để biến token thành số (phù hợp với embedding), nhóm xây vocab gồm:
- `<pad>`: dùng để pad trong batch.
- `<unk>`: thay cho token ngoài vocab.
- `<sos>`: đánh dấu bắt đầu câu đích.
- `<eos>`: đánh dấu kết thúc câu đích.

Vocab giới hạn top-10k để:
- Giảm kích thước lớp output (Linear) ở decoder, giúp train nhanh hơn.
- Giảm nhiễu do các từ quá hiếm.

Các file vocab lưu ở `dataset/data/task1/vocab/vocab.en.json` và `dataset/data/task1/vocab/vocab.de.json`.
Trong đó thường có:
- `stoi`: mapping token → id.
- `itos`: mapping id → token.
- `pad_idx`, `unk_idx`, `sos_idx`, `eos_idx`: chỉ số của token đặc biệt (dùng xuyên suốt train/inference).

### 3.3. Vì sao cần `<sos>`/`<eos>` cho câu đích
Decoder sinh câu theo từng bước, nên cần một quy ước:
- `<sos>` giúp decoder “biết bắt đầu từ đâu”.
- `<eos>` giúp decoder “biết khi nào dừng”.

Không có `<eos>`, suy luận sẽ phải dừng bằng độ dài tối đa, dễ sinh câu dài bất thường hoặc lặp.

---

## 4. Chiến lược huấn luyện và Teacher Forcing

Phần teacher forcing đã được giải thích ở Phần 2.3. Ở đây, nhóm mô tả cách áp dụng nó trong pipeline huấn luyện.

### 4.1. Mục tiêu tối ưu
Ta tối ưu hóa negative log-likelihood tương đương Cross-Entropy theo từng bước:
$$
\mathcal{L} = \sum_{t=1}^{T_y} -\log P(y_t \mid y_{<t}, \mathbf{x})
$$

### 4.2. Teacher forcing ratio
Trong mỗi bước decode khi train:
- Với xác suất $p$ (ví dụ $p=0.5$), input tiếp theo lấy từ ground truth.
- Với xác suất $1-p$, input tiếp theo lấy từ token mô hình dự đoán.

Thiết kế này giúp mô hình học nhanh hơn giai đoạn đầu, đồng thời vẫn “làm quen” với tình huống phải tự dùng dự đoán.

### 4.3. Loss bỏ qua padding
Vì `tgt_batch` có `<pad>`, loss cần đặt `ignore_index=pad_idx` để không phạt trên vị trí pad. Đây là chi tiết bắt buộc để loss phản ánh đúng chất lượng dự đoán từ thật.

---

## 5. Cấu hình và tham số điều chỉnh

Các tham số dưới đây lấy đúng theo phần “Tham số khuyến nghị” và “Huấn luyện mô hình” trong `ĐỒ ÁN.md`:

- **Hidden size**: 512
- **Embedding dim**: 256–512
- **Số layer LSTM**: 2
- **Dropout**: 0.3–0.5
- **Teacher forcing ratio**: 0.5
- **Loss**: `nn.CrossEntropyLoss(ignore_index=pad_idx)`
- **Optimizer**: `Adam(lr=0.001)`
- **Epoch**: 10–20
- **Early stopping**: dừng nếu `val_loss` không giảm sau 3 epoch
- **Batch size**: 32–128
- **Giới hạn độ dài suy luận**: dừng khi gặp `<eos>` hoặc đạt 50 token

Khi viết báo cáo thực nghiệm, nhóm chỉ cần ghi rõ “mình chọn giá trị nào trong các khoảng/khuyến nghị trên”, để người đọc chạy lại được.

---

# PHẦN 4: HƯỚNG DẪN TRIỂN KHAI THỰC NGHIỆM

Phần này mang tính “làm theo được”, mô tả đúng những gì repo đang có và những gì cần triển khai tiếp để chạy huấn luyện/suy luận.

## 1. Chuẩn bị dữ liệu (xử lý dữ liệu, dataloader, padding/packing)

### 1.1. Dữ liệu đầu vào đã có trong repo
Repo đã chuẩn bị sẵn các file tokenized:
- Train: `dataset/data/task1/tok/train.lc.norm.tok.en` và `train.lc.norm.tok.de`
- Val: `dataset/data/task1/tok/val.lc.norm.tok.en` và `val.lc.norm.tok.de`
- Test (ví dụ): `dataset/data/task1/tok/test_2018_flickr.lc.norm.tok.en` và `test_2018_flickr.lc.norm.tok.de`

Vocab đã có ở:
- `dataset/data/task1/vocab/vocab.en.json`
- `dataset/data/task1/vocab/vocab.de.json`

### 1.2. Dataset và DataLoader
Trong `src/data.py` đã có:
- `TranslationDataset(src_tok_path, tgt_tok_path)`: đọc từng dòng, tách token theo khoảng trắng.
- `collate_fn_en_de(batch, src_stoi, tgt_stoi)`: chuyển token → id, thêm `<sos>/<eos>` cho target, pad và trả về tensor.

Output của `collate_fn_en_de` gồm:
- `src_batch`: `[B, T_src]`
- `src_lengths`: `[B]`
- `tgt_batch`: `[B, T_tgt]` (đã có `<sos>` và `<eos>`)
- `tgt_lengths`: `[B]`

### 1.3. Padding, sorting và packing
Để LSTM chạy đúng trên batch có độ dài khác nhau:
- `src_batch` và `tgt_batch` được pad bằng `pad_sequence`.
- Batch được sort theo `src_lengths` giảm dần.

Khi đưa vào encoder LSTM, ta dùng `pack_padded_sequence` để “bỏ qua” phần pad trong tính toán. Điều này giúp:
- Tốc độ nhanh hơn.
- Gradient sạch hơn (không bị ảnh hưởng bởi pad).

## 2. Xây dựng mô hình (triển khai mô hình đúng Encoder–Decoder LSTM)

### 2.1. Encoder
Encoder thường gồm:
- `nn.Embedding(src_vocab_size, emb_dim, padding_idx=pad_idx)`
- `nn.LSTM(emb_dim, hidden_size, num_layers=..., batch_first=True, dropout=...)`

Đầu vào encoder dùng `src_batch` và `src_lengths` (cho packing). Đầu ra dùng để khởi tạo decoder là `(h_n, c_n)` của encoder.

### 2.2. Decoder
Decoder thường gồm:
- `nn.Embedding(tgt_vocab_size, emb_dim, padding_idx=pad_idx)`
- `nn.LSTM(emb_dim, hidden_size, num_layers=..., batch_first=True, dropout=...)`
- `nn.Linear(hidden_size, tgt_vocab_size)`

Khởi tạo decoder:
- `h_0, c_0` của decoder lấy từ encoder (context cố định).

Trong vòng lặp theo thời gian, decoder tạo logits cho từng bước để tính loss.

### 2.3. Lưu ý về kích thước tensor
Để tránh lỗi shape khi tính `CrossEntropyLoss`:
- Logits nên reshape về `[B*(T_tgt-1), V_tgt]`.
- Target (nhãn) reshape về `[B*(T_tgt-1)]`.

## 3. Huấn luyện mô hình (có early stopping, lưu checkpoint)

### 3.1. Cấu hình loss và optimizer
- Loss: `nn.CrossEntropyLoss(ignore_index=pad_idx)`
- Optimizer: `torch.optim.Adam(model.parameters(), lr=1e-3)`

### 3.2. Vòng lặp huấn luyện cơ bản
Một epoch tiêu chuẩn gồm:
1) `model.train()`
2) Lặp qua `train_loader`:
	- Chạy encoder.
	- Chạy decoder với teacher forcing ratio.
	- Tính loss (bỏ qua pad), `loss.backward()`, `optimizer.step()`.
3) `model.eval()` và tính `val_loss` (không teacher forcing hoặc dùng ratio thấp hơn, nhưng quan trọng là không update gradient).

### 3.3. Early stopping và lưu checkpoint
Để mô hình không overfit và tiết kiệm thời gian:
- Theo dõi `val_loss` mỗi epoch.
- Nếu `val_loss` giảm: lưu `best_model.pth`.
- Nếu `val_loss` không giảm sau N epoch liên tiếp (ví dụ 3): dừng sớm (early stopping).

Checkpoint nên lưu tối thiểu:
- `state_dict` mô hình.
- `state_dict` optimizer (tùy chọn).
- Các chỉ số quan trọng: epoch, best_val_loss, các `pad_idx/sos_idx/eos_idx`, đường dẫn vocab.


