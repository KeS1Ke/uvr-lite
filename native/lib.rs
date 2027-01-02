//! Synchronous float32 kernels. Python owns all input/output buffers.
//! Callbacks borrow the batch only until return. No pointer escapes a call.
mod files;
use std::slice;

type Predict = extern "C" fn(*mut f32, usize, usize, usize, usize, usize) -> i32;

// SAFETY: caller supplies disjoint, contiguous arrays of the specified lengths.
// Input is interleaved stereo (or mono), output is interleaved stereo, initially zero.
#[no_mangle]
unsafe extern "C" fn separate_v2(
    input: *const f32,
    output: *mut f32,
    frames: usize,
    channels: usize,
    chunk: usize,
    overlap: usize,
    hop: usize,
    batch: usize,
    shifts: usize,
    tta: bool,
    predict: Predict,
) -> i32 {
    if frames == 0
        || !(1..=2).contains(&channels)
        || !(1..=chunk).contains(&overlap)
        || batch == 0
        || shifts == 0
    {
        return -1;
    }
    let source = slice::from_raw_parts(input, frames * channels);
    let result = slice::from_raw_parts_mut(output, frames * 2);
    // Offset the STFT grid between estimates of the same sample. With an
    // integral number of hops per step, all windows repeat the same phase.
    let stride = chunk / overlap;
    let step = if overlap > 1 && hop >= overlap && stride >= hop {
        let phase = hop / overlap;
        (stride - phase) / hop * hop + phase
    } else {
        stride
    };
    let border = chunk - step;
    let fade = (chunk / 4).min(border);
    let pad = border.min(frames - 1);
    let end_audio = frames + pad;
    let total = end_audio + pad;
    let mut data = vec![0.; batch.min(end_audio.div_ceil(step)) * chunk * 2];
    // A single rolling window replaces the full-song weight and sum tensors.
    let mut ring = vec![[0f32; 3]; chunk];
    let variants = if tta { 3 } else { 1 };
    for variant in 0..variants {
        let sign = if variant == 2 { -1. } else { 1. };
        let swap = usize::from(variant == 1);
        for pass in 0..shifts {
            let shift = pass * (frames / shifts);
            let mut start = 0;
            // The right context can be read by the model, but never needs a
            // window of its own. Only accumulate samples that will be drained.
            while start < end_audio {
                let count = batch.min((end_audio - start).div_ceil(step));
                for j in 0..count {
                    let offset = start + j * step;
                    let len = (total - offset).min(chunk);
                    let buf = &mut data[j * 2 * chunk..(j + 1) * 2 * chunk];
                    for i in 0..len {
                        let pos = offset + i;
                        let idx = if pos < pad {
                            pad - pos
                        } else if pos >= frames + pad {
                            2 * frames + pad - 2 - pos
                        } else {
                            pos - pad
                        };
                        let base = (idx + frames - shift) % frames * channels;
                        buf[i] = sign * source[base + swap.min(channels - 1)];
                        buf[i + chunk] = sign * source[base + (1 - swap).min(channels - 1)];
                    }
                    for ch in buf.chunks_exact_mut(chunk) {
                        if len > chunk / 2 {
                            for k in len..chunk {
                                ch[k] = ch[2 * len - 2 - k];
                            }
                        } else {
                            ch[len..].fill(0.);
                        }
                    }
                }
                let end = (start + count * step).min(end_audio);
                if predict(data.as_mut_ptr(), count, variant, pass, end, end_audio) != 0 {
                    return 1;
                }
                for j in 0..count {
                    let offset = start + j * step;
                    let len = chunk.min(end_audio - offset);
                    let buf = &data[j * 2 * chunk..(j + 1) * 2 * chunk];
                    for i in 0..len {
                        let edge = if offset == 0 { chunk } else { i }.min(
                            if offset + step >= end_audio {
                                chunk
                            } else {
                                chunk - 1 - i
                            },
                        );
                        let w = if edge < fade {
                            edge as f32 / (fade - 1).max(1) as f32
                        } else {
                            1.
                        };
                        let cell = &mut ring[(offset + i) % chunk];
                        cell[0] += buf[i] * w;
                        cell[1] += buf[chunk + i] * w;
                        cell[2] += w;
                    }
                    // No later window can touch this prefix. Undo shift and TTA in place.
                    for pos in offset..offset + step.min(len) {
                        let cell = std::mem::take(&mut ring[pos % chunk]);
                        if (pad..pad + frames).contains(&pos) {
                            let dst = (pos - pad + frames - shift) % frames * 2;
                            let scale = sign / (variants * shifts) as f32;
                            for c in 0..2 {
                                let value = cell[c ^ swap] / cell[2];
                                if !value.is_finite() {
                                    return -2;
                                }
                                result[dst + c] += value * scale;
                            }
                        }
                    }
                }
                start = end;
            }
        }
    }
    0
}

// SAFETY: non-aliasing interleaved buffers, channel counts are equal or mono.
// Peak detection is only needed on the analysis pass.
#[no_mangle]
unsafe extern "C" fn mix_block(
    a: *const f32,
    na: usize,
    ca: usize,
    ga: f32,
    b: *const f32,
    nb: usize,
    cb: usize,
    gb: f32,
    out: *mut f32,
    gain: f32,
    measure: bool,
) -> f32 {
    let a = slice::from_raw_parts(a, na * ca);
    let b = slice::from_raw_parts(b, nb * cb);
    let channels = ca.max(cb);
    let output = slice::from_raw_parts_mut(out, na.max(nb) * channels);

    if ca == cb && na == nb {
        for ((x, y), v) in a.iter().zip(b).zip(output.iter_mut()) {
            *v = (x * ga + y * gb) * gain;
        }
    } else {
        for (i, frame) in output.chunks_exact_mut(channels).enumerate() {
            for (c, v) in frame.iter_mut().enumerate() {
                let x = a.get(i * ca + c.min(ca - 1)).copied().unwrap_or(0.);
                let y = b.get(i * cb + c.min(cb - 1)).copied().unwrap_or(0.);
                *v = (x * ga + y * gb) * gain;
            }
        }
    }
    if !measure {
        return 0.;
    }
    // Absolute IEEE-754 values sort like unsigned integers, including +0.
    // Independent lanes allow vector reduction without enabling fast-math.
    let mut peaks = [0u32; 8];
    let mut chunks = output.chunks_exact(8);
    for chunk in &mut chunks {
        for i in 0..8 {
            peaks[i] = peaks[i].max(chunk[i].abs().to_bits());
        }
    }
    let mut peak = *peaks.iter().max().unwrap();
    for v in chunks.remainder() {
        peak = peak.max(v.abs().to_bits());
    }
    f32::from_bits(peak)
}

#[no_mangle]
extern "C" fn normalization(peak: f32) -> f32 {
    if peak < 1e-4 {
        1.
    } else {
        (0.891 / peak).min(100.)
    }
}

// SAFETY: disjoint, interleaved stereo samples of equal length. The decoded
// mixture is no longer needed after all shifts, so replace it with the backing.
#[no_mangle]
unsafe extern "C" fn residual(mix: *mut f32, vocals: *const f32, samples: usize, peaks: *mut f32) {
    let mix = slice::from_raw_parts_mut(mix, samples);
    let vocals = slice::from_raw_parts(vocals, samples);
    let (mut voice, mut backing) = (0f32, 0f32);
    for (m, v) in mix.iter_mut().zip(vocals) {
        *m -= v;
        voice = voice.max(v.abs());
        backing = backing.max(m.abs());
    }
    *peaks = voice;
    *peaks.add(1) = backing;
}
