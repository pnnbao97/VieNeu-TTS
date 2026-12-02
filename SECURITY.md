# Security Policy / Chính sách bảo mật

## Reporting a vulnerability / Báo cáo lỗ hổng

**Please do not report security vulnerabilities in public issues.**
**Vui lòng không báo lỗ hổng bảo mật trong issue công khai.**

Report privately through GitHub instead:
Hãy báo riêng qua GitHub:

👉 **[Security → Report a vulnerability](https://github.com/pnnbao97/VieNeu-TTS/security/advisories/new)**

Please include / Vui lòng gửi kèm:

- Affected version(s) and backend (ONNX/CPU, PyTorch/GPU, Web UI, API server)
  Phiên bản và backend bị ảnh hưởng
- Steps to reproduce or a proof of concept
  Các bước tái hiện hoặc bằng chứng khái niệm
- Impact, and a suggested fix if you have one
  Mức độ ảnh hưởng, và hướng sửa nếu có

## What happens next / Quy trình xử lý

1. We aim to acknowledge your report within **7 days**.
   Chúng tôi cố gắng phản hồi trong vòng **7 ngày**.
2. We confirm the issue, work on a fix privately, and release a patched version.
   Chúng tôi xác nhận lỗi, sửa trong kênh riêng và phát hành bản vá.
3. We publish a GitHub Security Advisory, request a CVE when appropriate, and
   credit you as the reporter unless you prefer to stay anonymous.
   Chúng tôi công bố advisory, xin CVE khi phù hợp, và ghi công bạn là người
   báo lỗi (trừ khi bạn muốn ẩn danh).

## Supported versions / Phiên bản được hỗ trợ

Security fixes are released for the **latest version** of the `vieneu` package
on PyPI. Please upgrade before reporting: `pip install -U vieneu`.

Bản vá bảo mật được phát hành cho **phiên bản mới nhất** của gói `vieneu` trên
PyPI. Vui lòng cập nhật trước khi báo: `pip install -U vieneu`.

## Scope / Phạm vi

This policy covers the open-source code in this repository (the `vieneu` SDK,
the Web UI and the API server in `apps/`). Model weights and voice data are
covered only where loading them can affect the security of the host, for
example by executing code.

Chính sách này áp dụng cho mã nguồn mở trong repository (SDK `vieneu`, Web UI
và API server trong `apps/`). Trọng số model và dữ liệu giọng chỉ thuộc phạm vi
khi việc tải chúng có thể ảnh hưởng tới an toàn của máy chạy, ví dụ chạy code.

## Past advisories / Các advisory đã công bố

See / Xem: <https://github.com/pnnbao97/VieNeu-TTS/security/advisories>
