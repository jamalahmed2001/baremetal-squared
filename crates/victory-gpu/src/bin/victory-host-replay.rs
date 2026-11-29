//! Offline host-path replay entrypoint (follow / prep / sync / backend).

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    victory_gpu::native::host_replay::run(&args);
}
