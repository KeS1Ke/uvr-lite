//! UTF-8 filenames from the GUI. All strings are borrowed for one synchronous call.
use std::{
    collections::{HashMap, HashSet},
    ffi::{c_char, CStr},
    fs,
    path::Path,
};

type Emit = extern "C" fn(*const u8, usize);
fn emit_text(emit: Emit, s: &str) {
    emit(s.as_ptr(), s.len())
}

fn split(stem: &str) -> Option<(String, usize)> {
    let mut name = stem;
    if let Some((prefix, suffix)) = stem.rsplit_once('-') {
        if !suffix.starts_with('0')
            && suffix != "1"
            && !suffix.is_empty()
            && suffix.bytes().all(|c| c.is_ascii_digit())
        {
            name = prefix;
        }
    }
    for (i, kind) in ["vocals", "instrumental", "inst"].iter().enumerate() {
        if let Some(base) = name.to_ascii_lowercase().strip_suffix(kind) {
            if base.len() > 1 && (base.ends_with(['-', '_']) || (i != 2 && base.ends_with(' '))) {
                return Some((
                    format!("{}{}", &name[..base.len() - 1], &stem[name.len()..]),
                    i.min(1),
                ));
            }
        }
    }
    None
}

#[no_mangle]
unsafe extern "C" fn split_name(stem: *const c_char, emit: Emit) -> i32 {
    let Some((base, kind)) = split(&CStr::from_ptr(stem).to_string_lossy()) else {
        return -1;
    };
    emit_text(emit, &base);
    kind as i32
}

// Input pairs are resolved directory and original filename, sorted by the caller.
// A missing partner is represented by n. (n, n) never occurs.
#[no_mangle]
unsafe extern "C" fn pair_names(
    names: *const *const c_char,
    n: usize,
    emit: extern "C" fn(usize, usize),
) {
    let mut seen = HashMap::new();
    let mut groups: Vec<[usize; 2]> = Vec::new();
    for i in 0..n {
        let dir = CStr::from_ptr(*names.add(i * 2)).to_bytes();
        let stem = CStr::from_ptr(*names.add(i * 2 + 1)).to_string_lossy();
        if let Some((base, kind)) = split(&stem) {
            let idx = *seen.entry((dir, base.to_lowercase())).or_insert_with(|| {
                groups.push([n, n]);
                groups.len() - 1
            });
            if groups[idx][kind] == n {
                groups[idx][kind] = i;
            } else {
                emit(i, n);
            }
        } else {
            emit(n, i);
        }
    }
    for [a, b] in groups {
        if a == n || b == n {
            emit(a.min(b), n)
        } else {
            emit(a, b)
        }
    }
}

fn directory(dir: &Path, stem: &str, ext: &str, emit: Emit) -> std::io::Result<()> {
    if !ext.is_empty() {
        for i in 1.. {
            let num = if i == 1 {
                String::new()
            } else {
                format!("-{i}")
            };
            let name = format!("{stem}-mix{num}.{ext}");
            if !dir.join(&name).try_exists()? {
                emit_text(emit, &name);
                return Ok(());
            }
        }
    }
    let mut occupied = HashSet::new();
    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if stem.is_empty() {
            if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                if [
                    "wav", "flac", "mp3", "m4a", "ogg", "opus",
                    "aiff", "aif", "aac", "wma", "alac", "ape",
                    "wv", "caf", "w64", "rf64", "webm", "mp4",
                ]
                .contains(&ext.to_ascii_lowercase().as_str())
                    && path.is_file()
                {
                    files.push(path);
                }
            }
        } else if let Some((base, _)) = path.file_stem().and_then(|s| s.to_str()).and_then(split) {
            occupied.insert(base.to_lowercase());
        }
    }
    if stem.is_empty() {
        files.sort_by_cached_key(|p| p.file_name().unwrap().to_string_lossy().to_lowercase());
        for path in files {
            emit_text(emit, &path.to_string_lossy());
        }
    } else {
        for i in 1.. {
            let name = if i == 1 {
                stem.to_owned()
            } else {
                format!("{stem}-{i}")
            };
            if !occupied.contains(&name.to_lowercase()) {
                emit_text(emit, &name);
                break;
            }
        }
    }
    Ok(())
}

#[no_mangle]
unsafe extern "C" fn directory_names(
    dir: *const c_char,
    stem: *const c_char,
    ext: *const c_char,
    emit: Emit,
) -> i32 {
    let dir = CStr::from_ptr(dir).to_string_lossy();
    let stem = CStr::from_ptr(stem).to_string_lossy();
    let ext = CStr::from_ptr(ext).to_string_lossy();
    match directory(Path::new(dir.as_ref()), &stem, &ext, emit) {
        Ok(()) => 0,
        Err(err) => {
            emit_text(emit, &err.to_string());
            1
        }
    }
}

// A single serial queue prevents concurrent GPU jobs from duplicating model state.
#[no_mangle]
unsafe extern "C" fn run_batch(total: usize, job: extern "C" fn(usize) -> i32, counts: *mut usize) {
    let stats = std::slice::from_raw_parts_mut(counts, 2);
    for i in 0..total {
        match job(i) {
            0 => stats[0] += 1,
            1 => stats[1] += 1,
            _ => break,
        }
    }
}
