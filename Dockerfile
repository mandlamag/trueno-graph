# syntax=docker/dockerfile:1

FROM rust:bookworm

RUN rustup component add clippy rustfmt llvm-tools-preview && \
    cargo install cargo-llvm-cov --locked

WORKDIR /usr/src/trueno-graph

COPY Cargo.toml Cargo.lock ./
COPY src/ src/
COPY examples/ examples/
COPY benches/ benches/
COPY tests/ tests/
RUN cargo fetch

CMD ["cargo", "test", "--features", "storage"]
