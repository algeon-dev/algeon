//! Feature names stored in a forest model file.
//!
//! Neither the Treelite checkpoint nor nvForest's importer keeps them, so they
//! are read from the original bytes.

use query_planning::plan::MlForestModelFormat;

/// Nesting depth of a UBJSON value the scanner follows; XGBoost models nest
/// about ten levels.
const MAX_UBJSON_DEPTH: usize = 64;

/// A model file whose feature names cannot be read, although nvForest accepts
/// the forest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct UnreadableFeatureNames;

/// The feature names of a model file in feature order, or `None` when the
/// format stores none or training received none.
///
/// LightGBM writes `Column_0`, `Column_1`, ... for a training matrix without
/// names, so a file with exactly that sequence has no names.
pub(super) fn read_feature_names(
    bytes: &[u8],
    format: MlForestModelFormat,
) -> Result<Option<Vec<String>>, UnreadableFeatureNames> {
    let names = match format {
        MlForestModelFormat::XgboostJson => Json { bytes }.xgboost_feature_names().ok_or(UnreadableFeatureNames)?,
        MlForestModelFormat::XgboostUbjson => Ubjson { bytes }.xgboost_feature_names().ok_or(UnreadableFeatureNames)?,
        MlForestModelFormat::LightGbm => lightgbm(bytes)?,
        MlForestModelFormat::XgboostLegacy | MlForestModelFormat::TreeliteCheckpoint => Vec::new(),
    };
    Ok((!names.is_empty()).then_some(names))
}

/// A forward scanner over a JSON model. Treelite's reader accepts `NaN` and
/// `Infinity`, which XGBoost writes for such values and `serde_json` rejects,
/// so every scalar outside the names is skipped without being parsed.
struct Json<'a> {
    bytes: &'a [u8],
}

impl<'a> Json<'a> {
    fn xgboost_feature_names(mut self) -> Option<Vec<String>> {
        if !self.find_key("learner")? {
            return None;
        }
        if !self.find_key("feature_names")? {
            return Some(Vec::new());
        }
        self.expect(b'[')?;
        let mut names = Vec::new();
        while self.peek()? != b']' {
            if !names.is_empty() {
                self.expect(b',')?;
            }
            names.push(self.text()?);
        }
        Some(names)
    }

    /// Advances to the value of `key` in the object that starts here, and
    /// returns whether the object has the key.
    fn find_key(&mut self, key: &str) -> Option<bool> {
        self.expect(b'{')?;
        while self.peek()? != b'}' {
            let found = self.text()? == key;
            self.expect(b':')?;
            if found {
                return Some(true);
            }
            self.skip()?;
            if self.peek()? != b'}' {
                self.expect(b',')?;
            }
        }
        Some(false)
    }

    /// Skips one value. Brackets are counted instead of matched by kind,
    /// because the importer validates the document.
    fn skip(&mut self) -> Option<()> {
        let mut depth = 0_usize;
        loop {
            match self.peek()? {
                b'"' => self.string().map(drop)?,
                b'{' | b'[' => {
                    self.advance(1);
                    depth += 1;
                },
                b'}' | b']' => {
                    self.advance(1);
                    depth = depth.checked_sub(1)?;
                },
                b',' | b':' if depth > 0 => self.advance(1),
                _ => {
                    let length = self.bytes.iter().position(|byte| b",:]}\"[{ \t\r\n".contains(byte))?;
                    if length == 0 {
                        return None;
                    }
                    self.advance(length);
                },
            }
            if depth == 0 {
                return Some(());
            }
        }
    }

    fn text(&mut self) -> Option<String> {
        serde_json::from_slice(self.string()?).ok()
    }

    /// A string with its quotes and escapes.
    fn string(&mut self) -> Option<&'a [u8]> {
        if self.peek()? != b'"' {
            return None;
        }
        let mut escaped = false;
        let end = self.bytes[1..].iter().position(|byte| {
            let closes = *byte == b'"' && !escaped;
            escaped = *byte == b'\\' && !escaped;
            closes
        })?;
        let (string, rest) = self.bytes.split_at(end + 2);
        self.bytes = rest;
        Some(string)
    }

    fn expect(&mut self, byte: u8) -> Option<()> {
        (self.peek()? == byte).then(|| self.advance(1))
    }

    /// The next byte that is not whitespace.
    fn peek(&mut self) -> Option<u8> {
        self.bytes = self.bytes.trim_ascii_start();
        self.bytes.first().copied()
    }

    fn advance(&mut self, length: usize) {
        self.bytes = &self.bytes[length..];
    }
}

/// Reads the `feature_names=` line of the header that precedes the first tree.
/// LightGBM separates the names with spaces and stores none that contain one.
fn lightgbm(bytes: &[u8]) -> Result<Vec<String>, UnreadableFeatureNames> {
    let line = bytes
        .split(|byte| *byte == b'\n')
        .take_while(|line| !line.starts_with(b"Tree="))
        .find_map(|line| line.strip_prefix(b"feature_names="));
    let names = str::from_utf8(line.unwrap_or_default())
        .map_err(|_| UnreadableFeatureNames)?
        .split_ascii_whitespace()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let generated = names.iter().enumerate().all(|(index, name)| *name == format!("Column_{index}"));
    Ok(if generated { Vec::new() } else { names })
}

/// A forward scanner over UBJSON. Every method returns `None` for malformed or
/// truncated input.
struct Ubjson<'a> {
    bytes: &'a [u8],
}

/// Optional element type and count that can precede a container's elements. A
/// container with a count has no end marker.
struct Container {
    element: Option<u8>,
    count: Option<usize>,
}

impl<'a> Ubjson<'a> {
    fn xgboost_feature_names(mut self) -> Option<Vec<String>> {
        if self.byte()? != b'{' {
            return None;
        }
        if self.find_key(b"learner")?? != b'{' {
            return None;
        }
        let Some(marker) = self.find_key(b"feature_names")? else {
            return Some(Vec::new());
        };
        if marker != b'[' {
            return None;
        }
        let container = self.container()?;
        let mut names = Vec::new();
        while let Some(marker) = self.next_element(&container, names.len(), b']')? {
            if marker != b'S' {
                return None;
            }
            names.push(str::from_utf8(self.text()?).ok()?.to_owned());
        }
        Some(names)
    }

    /// Advances to the value of `key` in the object whose marker was just
    /// read, and returns the value's marker, or `Some(None)` when the object
    /// ends without the key.
    fn find_key(&mut self, key: &[u8]) -> Option<Option<u8>> {
        let container = self.container()?;
        let mut entries = 0;
        while !self.at_end(&container, entries, b'}')? {
            let found = self.text()? == key;
            let marker = self.element_marker(&container)?;
            if found {
                return Some(Some(marker));
            }
            self.skip(marker, 0)?;
            entries += 1;
        }
        Some(None)
    }

    fn skip(&mut self, marker: u8, depth: usize) -> Option<()> {
        if let Some(size) = fixed_size(marker) {
            return self.take(size).map(drop);
        }
        match marker {
            b'S' | b'H' => self.text().map(drop),
            b'[' | b'{' if depth < MAX_UBJSON_DEPTH => {
                let container = self.container()?;
                if let (b'[', Some(size), Some(count)) =
                    (marker, container.element.and_then(fixed_size), container.count)
                {
                    return self.take(size.checked_mul(count)?).map(drop);
                }
                let end = if marker == b'[' { b']' } else { b'}' };
                let mut elements = 0;
                while !self.at_end(&container, elements, end)? {
                    if marker == b'{' {
                        self.text()?;
                    }
                    let element = self.element_marker(&container)?;
                    self.skip(element, depth + 1)?;
                    elements += 1;
                }
                Some(())
            },
            _ => None,
        }
    }

    fn next_element(&mut self, container: &Container, read: usize, end: u8) -> Option<Option<u8>> {
        if self.at_end(container, read, end)? { Some(None) } else { self.element_marker(container).map(Some) }
    }

    /// Whether the container ends after `read` elements; consumes its end
    /// marker when it has one.
    fn at_end(&mut self, container: &Container, read: usize, end: u8) -> Option<bool> {
        if let Some(count) = container.count {
            return Some(read == count);
        }
        let ended = *self.bytes.first()? == end;
        if ended {
            self.byte()?;
        }
        Some(ended)
    }

    fn element_marker(&mut self, container: &Container) -> Option<u8> {
        match container.element {
            Some(element) => Some(element),
            None => self.byte(),
        }
    }

    fn container(&mut self) -> Option<Container> {
        let mut container = Container { element: None, count: None };
        if self.bytes.first() == Some(&b'$') {
            self.byte()?;
            container.element = Some(self.byte()?);
        }
        if self.bytes.first() == Some(&b'#') {
            self.byte()?;
            container.count = Some(self.length()?);
        }
        // An element type is only valid together with a count.
        (container.element.is_none() || container.count.is_some()).then_some(container)
    }

    /// A length-prefixed string without its marker, which is also the form of
    /// an object key.
    fn text(&mut self) -> Option<&'a [u8]> {
        let length = self.length()?;
        self.take(length)
    }

    fn length(&mut self) -> Option<usize> {
        let marker = self.byte()?;
        let value = self.take(fixed_size(marker)?)?;
        let length = match marker {
            b'i' => i64::from(i8::from_be_bytes(value.try_into().ok()?)),
            b'U' => i64::from(value[0]),
            b'I' => i64::from(i16::from_be_bytes(value.try_into().ok()?)),
            b'l' => i64::from(i32::from_be_bytes(value.try_into().ok()?)),
            b'L' => i64::from_be_bytes(value.try_into().ok()?),
            _ => return None,
        };
        usize::try_from(length).ok()
    }

    fn byte(&mut self) -> Option<u8> {
        self.take(1).map(|byte| byte[0])
    }

    fn take(&mut self, length: usize) -> Option<&'a [u8]> {
        let (taken, rest) = self.bytes.split_at_checked(length)?;
        self.bytes = rest;
        Some(taken)
    }
}

/// Payload bytes after the marker of a value whose size its type fixes.
fn fixed_size(marker: u8) -> Option<usize> {
    match marker {
        b'Z' | b'T' | b'F' => Some(0),
        b'i' | b'U' | b'C' => Some(1),
        b'I' => Some(2),
        b'l' | b'd' => Some(4),
        b'L' | b'D' => Some(8),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use query_planning::plan::MlForestModelFormat;

    use super::{UnreadableFeatureNames, read_feature_names};

    fn names(bytes: &[u8], format: MlForestModelFormat) -> Result<Option<Vec<String>>, UnreadableFeatureNames> {
        read_feature_names(bytes, format)
    }

    fn some(expected: &[&str]) -> Result<Option<Vec<String>>, UnreadableFeatureNames> {
        Ok(Some(expected.iter().map(|name| (*name).to_owned()).collect()))
    }

    #[test]
    fn text_formats_store_names_and_mark_their_absence() {
        let json = br#"{"version":[3,0,0],"learner":{"gradient_booster":{"x":[1.5]},"feature_names":["b","a c"]}}"#;
        assert_eq!(names(json, MlForestModelFormat::XgboostJson), some(&["b", "a c"]));
        assert_eq!(names(br#"{"learner":{"feature_names":[]}}"#, MlForestModelFormat::XgboostJson), Ok(None));
        // XGBoost writes values that are not finite as bare words.
        let special = br#"{ "a" : [NaN, -Infinity, {"b": "]\\\""}], "learner": {"c": NaN, "feature_names": ["d\u00e9", "\"e"] } }"#;
        assert_eq!(names(special, MlForestModelFormat::XgboostJson), some(&["d\u{e9}", "\"e"]));
        assert_eq!(names(br#"{"learner":{"x":Infinity}}"#, MlForestModelFormat::XgboostJson), Ok(None));
        // The names end three bytes before the end of the model.
        for length in 0..json.len() - 2 {
            assert_eq!(
                names(&json[..length], MlForestModelFormat::XgboostJson),
                Err(UnreadableFeatureNames),
                "{length}"
            );
        }

        let lightgbm = MlForestModelFormat::LightGbm;
        assert_eq!(names(b"tree\nfeature_names=b a\n\nTree=0\n", lightgbm), some(&["b", "a"]));
        assert_eq!(names(b"tree\nfeature_names=Column_0 Column_1\n\nTree=0\n", lightgbm), Ok(None));
        assert_eq!(
            names(b"tree\nfeature_names=Column_1 Column_0\n\nTree=0\n", lightgbm),
            some(&["Column_1", "Column_0"])
        );
        assert_eq!(names(b"tree\nTree=0\nfeature_names=late\n", lightgbm), Ok(None));
    }

    #[test]
    fn ubjson_names_follow_skipped_typed_and_nested_values() {
        let mut model = b"{L\0\0\0\0\0\0\0\x07learner{".to_vec();
        model.extend_from_slice(b"U\x01a[$d#U\x02\0\0\0\0\0\0\0\0");
        model.extend_from_slice(b"U\x01b{U\x01c[SU\x01xTZl\0\0\0\x01]}");
        model.extend_from_slice(b"U\x0dfeature_names[#U\x02SU\x01bSU\x03a c}}");
        let ubjson = MlForestModelFormat::XgboostUbjson;
        assert_eq!(names(&model, ubjson), some(&["b", "a c"]));
        // The names end three bytes before the end of the model.
        for length in 0..model.len() - 2 {
            assert_eq!(names(&model[..length], ubjson), Err(UnreadableFeatureNames), "{length}");
        }
        assert_eq!(names(b"{U\x07learner{}}", ubjson), Ok(None));
        let deep = [b"{U\x01a".as_slice(), &[b'['; 100_000]].concat();
        assert_eq!(names(&deep, ubjson), Err(UnreadableFeatureNames));
        let oversized = b"{U\x01a[$D#L\x7f\xff\xff\xff\xff\xff\xff\xff";
        assert_eq!(names(oversized, ubjson), Err(UnreadableFeatureNames));
    }
}
