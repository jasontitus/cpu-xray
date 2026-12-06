// Fixed-work benchmark: encode then decode a deterministic buffer.
use base64::{engine::general_purpose::STANDARD, Engine as _};
use std::hint::black_box;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("both");
    let iters: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2000);
    let size: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(64 * 1024);
    let mut x: u32 = 0x1234_5678;
    let input: Vec<u8> = (0..size).map(|_| { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x as u8 }).collect();
    let encoded = STANDARD.encode(&input);
    let mut enc_buf = vec![0u8; encoded.len()];
    let mut dec_buf = vec![0u8; size + 3];
    let mut check: u64 = 0;
    for _ in 0..iters {
        if mode != "decode" {
            let n = STANDARD.encode_slice(black_box(&input), &mut enc_buf).unwrap();
            check = check.wrapping_add(enc_buf[n - 1] as u64);
        }
        if mode != "encode" {
            let n = STANDARD.decode_slice(black_box(encoded.as_bytes()), &mut dec_buf).unwrap();
            check = check.wrapping_add(dec_buf[n - 1] as u64);
        }
    }
    println!("{check}");
}
