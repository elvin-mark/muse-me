//! Zero-dependency RGB image loader (PPM P6/P3, 24/32-bit BMP) and Base64 decoder.

use std::fs;
use std::path::Path;

use crate::core::error::{Error, Result};

/// Decoded 8-bit RGB image (`data.len() == width * height * 3`).
#[derive(Debug, Clone)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbImage {
    /// Load an image file (PPM or BMP) from disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Decode an image from in-memory bytes (PPM `P6`/`P3` or uncompressed 24/32-bit BMP).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.starts_with(b"P6") || bytes.starts_with(b"P3") {
            return decode_ppm(bytes);
        }
        if bytes.len() >= 54 && &bytes[0..2] == b"BM" {
            return decode_bmp(bytes);
        }
        Err(Error::Image(
            "unsupported image format (built-in zero-dep decoder supports PPM P6/P3 and 24/32-bit BMP)"
                .into(),
        ))
    }

    /// Decode from an OpenAI `image_url` string (`data:image/...;base64,...` or local file path).
    pub fn from_url_or_path(url: &str) -> Result<Self> {
        if let Some(rest) = url.strip_prefix("data:") {
            let Some((_, b64)) = rest.split_once(";base64,") else {
                return Err(Error::Image("invalid data URL (expected ;base64,)".into()));
            };
            let decoded = base64_decode(b64)?;
            Self::from_bytes(&decoded)
        } else {
            Self::from_file(Path::new(url))
        }
    }
}

fn decode_ppm(bytes: &[u8]) -> Result<RgbImage> {
    let mut pos = 0usize;
    let magic = next_ppm_token(bytes, &mut pos)?;
    let width: usize = next_ppm_token(bytes, &mut pos)?
        .parse()
        .map_err(|_| Error::Image("invalid PPM width".into()))?;
    let height: usize = next_ppm_token(bytes, &mut pos)?
        .parse()
        .map_err(|_| Error::Image("invalid PPM height".into()))?;
    let maxval: usize = next_ppm_token(bytes, &mut pos)?
        .parse()
        .map_err(|_| Error::Image("invalid PPM maxval".into()))?;
    if width == 0 || height == 0 || maxval == 0 || maxval > 255 {
        return Err(Error::Image("invalid PPM header values".into()));
    }

    let expected = width * height * 3;
    if magic == "P6" {
        if pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos + expected > bytes.len() {
            return Err(Error::Image("truncated PPM P6 payload".into()));
        }
        Ok(RgbImage {
            width,
            height,
            data: bytes[pos..pos + expected].to_vec(),
        })
    } else if magic == "P3" {
        let mut data = Vec::with_capacity(expected);
        for _ in 0..expected {
            let v: u8 = next_ppm_token(bytes, &mut pos)?
                .parse()
                .map_err(|_| Error::Image("invalid PPM P3 pixel value".into()))?;
            data.push(v);
        }
        Ok(RgbImage {
            width,
            height,
            data,
        })
    } else {
        Err(Error::Image(format!("unsupported PPM magic '{magic}'")))
    }
}

fn next_ppm_token<'a>(bytes: &'a [u8], pos: &mut usize) -> Result<&'a str> {
    loop {
        while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        if *pos < bytes.len() && bytes[*pos] == b'#' {
            while *pos < bytes.len() && bytes[*pos] != b'\n' {
                *pos += 1;
            }
        } else {
            break;
        }
    }
    let start = *pos;
    while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
    if start == *pos {
        return Err(Error::Image("unexpected EOF in PPM header".into()));
    }
    std::str::from_utf8(&bytes[start..*pos])
        .map_err(|_| Error::Image("invalid UTF-8 in PPM".into()))
}

fn decode_bmp(bytes: &[u8]) -> Result<RgbImage> {
    let data_offset = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
    let width = i32::from_le_bytes(bytes[18..22].try_into().unwrap());
    let height_raw = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
    let bpp = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
    let compression = u32::from_le_bytes(bytes[30..34].try_into().unwrap());

    if width <= 0 || height_raw == 0 || compression != 0 || (bpp != 24 && bpp != 32) {
        return Err(Error::Image(
            "only uncompressed 24-bit and 32-bit BMP images are supported".into(),
        ));
    }

    let w = width as usize;
    let h = height_raw.unsigned_abs() as usize;
    let top_down = height_raw < 0;
    let bytes_per_px = (bpp / 8) as usize;
    let row_stride = (w * bytes_per_px + 3) & !3;

    if data_offset + h * row_stride > bytes.len() {
        return Err(Error::Image("truncated BMP pixel data".into()));
    }

    let mut data = vec![0u8; w * h * 3];
    for y in 0..h {
        let src_y = if top_down { y } else { h - 1 - y };
        let row = &bytes[data_offset + src_y * row_stride..];
        for x in 0..w {
            let dst = (y * w + x) * 3;
            let src = x * bytes_per_px;
            data[dst] = row[src + 2]; // R
            data[dst + 1] = row[src + 1]; // G
            data[dst + 2] = row[src]; // B
        }
    }
    Ok(RgbImage {
        width: w,
        height: h,
        data,
    })
}

/// Standard RFC 4648 Base64 decoder (ignores ASCII whitespace).
pub fn base64_decode(input: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = [0u8; 4];
    let mut count = 0usize;
    let mut pad = 0usize;

    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => {
                pad += 1;
                0
            }
            _ => {
                return Err(Error::Image(format!(
                    "invalid base64 character '{}'",
                    b as char
                )))
            }
        };
        buf[count] = val;
        count += 1;
        if count == 4 {
            out.push((buf[0] << 2) | (buf[1] >> 4));
            if pad < 2 {
                out.push((buf[1] << 4) | (buf[2] >> 2));
            }
            if pad < 1 {
                out.push((buf[2] << 6) | buf[3]);
            }
            count = 0;
            pad = 0;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_ppm_p6_and_base64() {
        let ppm = b"P6\n2 1\n255\n\x01\x02\x03\x04\x05\x06";
        let img = RgbImage::from_bytes(ppm).unwrap();
        assert_eq!(img.width, 2);
        assert_eq!(img.height, 1);
        assert_eq!(img.data, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(base64_decode("SGVsbG8=").unwrap(), b"Hello");

        // P3 ASCII PPM
        let p3 = b"P3\n# comment\n1 1\n255\n10 20 30\n";
        let img3 = RgbImage::from_bytes(p3).unwrap();
        assert_eq!(img3.data, vec![10, 20, 30]);

        // data URL with base64 PPM ("P6\n1 1\n255\n\x07\x08\x09")
        let data_url = "data:image/ppm;base64,UDYKMSAxCjI1NQoHCAk=";
        let img_url = RgbImage::from_url_or_path(data_url).unwrap();
        assert_eq!(img_url.data, vec![7, 8, 9]);
    }
}
