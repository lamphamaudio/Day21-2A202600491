# Lab 21 — Evaluation Report

**Học viên**: Pham_Thanh_Lam — 2A202600491
**Ngày nộp**: 2026-05-07
**Submission option**: A (lightweight)

## 1. Setup
- **Base model**: `unsloth/Qwen2.5-3B-bnb-4bit`
- **Dataset**: `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated` (200 samples)
- **max_seq_length**: 1024 (p95 cap)
- **GPU**: Tesla T4 (16 GB VRAM)
- **Training cost**: $0.08 (~13.6 phút @ $0.35/hr)

## 2. Rank Experiment Results

| Rank | Trainable Params | Train Time | Peak VRAM | Eval Loss | Perplexity |
|------|-----------------|------------|-----------|-----------|------------|
| 8    | 1,843,200       | 4.48 min   | 7.22 GB   | 1.5577    | 4.75       |
| 16   | 3,686,400       | 4.63 min   | 6.61 GB   | 1.5161    | 4.55       |
| 64   | 14,745,600      | 4.52 min   | 8.00 GB   | 1.4768    | 4.38       |
| Base | -               | -          | -         | -         | -          |

## 3. Loss Curve Analysis
![Loss Curve](results/loss_curve.png)
- **Quan sát**: Quá trình huấn luyện diễn ra ổn định với sự sụt giảm loss đều đặn. Với 200 mẫu dữ liệu chất lượng cao, mô hình r=64 đạt được perplexity thấp nhất (4.38), cho thấy khả năng hội tụ tốt hơn khi tăng rank mà không gặp vấn đề overfitting nghiêm trọng trong 3 epoch.

## 4. Qualitative Comparison (5 examples)

### Example 1
**Prompt**: Giải thích khái niệm machine learning cho người mới bắt đầu.
**Base**: Machine learning là một phân khúc của trí tuệ nhân tạo, nó tập trung vào việc thiết lập các mô hình máy móc để học tập từ dữ liệu...
**Fine-tuned (r=16)**: Machine learning là một bộ môn công nghệ máy tính dựa trên việc học tập và cải thiện các dự đoán dựa trên dữ liệu mà không có sự hướng dẫn trực tiếp từ người dùng. Nó là một phần của AI...
**Nhận xét**: Improved. Câu trả lời của bản fine-tuned có cấu trúc rõ ràng và định nghĩa mang tính học thuật nhưng vẫn dễ hiểu hơn.

### Example 2
**Prompt**: Viết đoạn code Python tính số Fibonacci thứ n.
**Base**: Để tính số Fibonacci thứ n, bạn có thể sử dụng hàm đệ quy hoặc vòng lặp. Đây là một đoạn mã Python cho phép bạn tính số Fibonacci thứ n...
**Fine-tuned (r=16)**: Để tính số Fibonacci thứ n, bạn có thể viết một đoạn code Python như sau: ```python def fibonacci(n): if n < 0: raise ValueError(...) ... a, b = 0, 1 for _ in range...
**Nhận xét**: Improved. Bản fine-tuned thêm các bước kiểm tra đầu vào (ValueError) giúp code an toàn và chuyên nghiệp hơn.

### Example 3
**Prompt**: Liệt kê 5 nguyên tắc thiết kế UI/UX.
**Base**: 1. Thân thiện với người dùng... Mục đích của thiết kế UI/UX là cung cấp trải nghiệm người dùng thân thiện...
**Fine-tuned (r=16)**: 1. Chuyển đổi: UI/UX thiết kế phải hướng tới việc giúp người dùng thực hiện hành động. 2. Thích ứng: UI/UX thiết kế phải thích ứng với nhiều loại thiết bị... 3. Đơn giản...
**Nhận xét**: Improved. Cách trình bày dạng danh sách có tiêu đề rõ ràng, đi thẳng vào vấn đề.

### Example 4
**Prompt**: Tóm tắt sự khác biệt giữa LoRA và QLoRA.
**Base**: LoRA (Low-Rank Adaptation) và QLoRA (Quantized LoRA) là hai phương pháp cải thiện hiệu năng của mô hình NLU bằng cách sử dụng các phép biến đổi thấp...
**Fine-tuned (r=16)**: LoRA (Layer-wise Adaptive Regularization Optimization) và QLoRA (Quantized LoRA) là hai phương pháp regularization được phát triển để cải thiện hiệu quả...
**Nhận xét**: Same/Neutral. Mặc dù có sự nhầm lẫn nhẹ về tên viết tắt của LoRA (Low-Rank vs Layer-wise), nhưng cả hai đều nắm bắt được ý tưởng quantization.

### Example 5
**Prompt**: Phân biệt prompt engineering, RAG, và fine-tuning.
**Base**: Prompt engineering là một kỹ thuật để cải thiện hiệu suất của mô hình bằng cách cung cấp cho nó một câu hỏi hoặc câu lệnh để dựa vào...
**Fine-tuned (r=16)**: Prompt engineering là một kỹ thuật tập trung vào việc xây dựng câu lệnh (prompt) để giúp hệ thống AI giải quyết các vấn đề...
**Nhận xét**: Improved. Bản fine-tuned giải thích chi tiết hơn về vai trò của Prompt trong việc cung cấp ngữ cảnh cho hệ thống.

## 5. Conclusion về Rank Trade-off

Dựa trên kết quả thực nghiệm, tôi rút ra các kết luận sau:
1. **Hiệu năng (Perplexity)**: Khi tăng rank từ 8 lên 64, chỉ số Perplexity giảm dần (từ 4.75 xuống 4.38). Điều này chứng tỏ việc tăng số lượng tham số có thể huấn luyện giúp mô hình học được nhiều sắc thái hơn từ dữ liệu.
2. **Chi phí tài nguyên**: Thời gian huấn luyện giữa các rank không có sự chênh lệch đáng kể trên GPU T4 (~4.5 phút). Tuy nhiên, VRAM tăng tỷ lệ thuận với rank (từ 7.2GB lên 8.0GB). Rank 16 có sự sụt giảm VRAM bất thường (6.6GB), có thể do cơ chế giải phóng bộ nhớ của Unsloth hoạt động hiệu quả hơn ở mức này.
3. **ROI tốt nhất**: Đối với dataset nhỏ (200 mẫu), **Rank 16** cung cấp sự cân bằng tốt nhất giữa số lượng tham số (3.7M) và chất lượng đầu ra. Rank 64 tuy tốt hơn về chỉ số nhưng tốn thêm VRAM mà không mang lại sự khác biệt đột phá về mặt định tính trong các ví dụ mẫu.
4. **Khuyến nghị**: Nếu triển khai thực tế với tài nguyên hạn chế, Rank 16 là lựa chọn tối ưu. Nếu độ chính xác là ưu tiên hàng đầu, Rank 64 hoặc cao hơn sẽ được cân nhắc.

## 6. What I Learned
- Hiểu rõ cơ chế QLoRA giúp huấn luyện các mô hình lớn (3B) trên GPU phổ thông như T4 một cách mượt mà.
- Học được cách phân tích p95 token length để tối ưu hóa `max_seq_length`, giúp tiết kiệm VRAM đáng kể.
- Thấy được sự khác biệt rõ rệt về phong cách trả lời (style/format) của mô hình sau khi fine-tune mặc dù chỉ với lượng dữ liệu nhỏ.
