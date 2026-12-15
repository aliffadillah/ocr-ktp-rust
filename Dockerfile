# syntax=docker/dockerfile:1
FROM rust:1-trixie AS build
WORKDIR /src
COPY rust/ktp-text rust/ktp-text
COPY rust/app rust/app
# The build downloads ONNX Runtime for the target (crate `ort`). Its binaries need
# glibc 2.38 and GCC 13 libraries or newer: Debian trixie has them, bookworm does not.
RUN cd rust/app && cargo build --release --locked

FROM debian:trixie-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app
WORKDIR /srv
COPY --from=build /src/rust/app/target/release/ktp-ocr /usr/local/bin/ktp-ocr
COPY --chown=app:app model_onnx ./model_onnx
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD bash -c 'exec 3<>/dev/tcp/127.0.0.1/8000 && printf "GET /health HTTP/1.0\r\n\r\n" >&3 && grep -q "200 OK" <&3'
# KTP_API_KEY is given at run time (--env-file .env), never stored in the image.
CMD ["ktp-ocr"]
