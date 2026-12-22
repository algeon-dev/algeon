//! Translation of SQL regular expressions into libcudf's syntax.
//!
//! DataFusion evaluates patterns with the Rust `regex` crate. libcudf reads a
//! similar syntax with other meanings: its `\w` and `\d` use other character
//! tables, its `$` also matches before a final line break, and its negated
//! `\W` and `\D` reject a line break. The pattern is therefore parsed by
//! `regex-syntax`, the parser of the `regex` crate, and written out again from
//! the parsed form, where every flag, class and case folding is already an
//! explicit set of characters.

use std::fmt::Write;

use regex_syntax::hir::{Class, ClassUnicode, Hir, HirKind, Look, Repetition};

/// Characters and classes a translated pattern may match in sequence, with
/// counted repetitions written out. libcudf keeps state for each of them for
/// every row it evaluates at the same time.
const MAX_POSITIONS: usize = 1_000;

/// Character ranges a translated pattern may hold. A Unicode `\w` has about
/// 750.
const MAX_CLASS_RANGES: usize = 4_096;

/// Writes `pattern` in libcudf's syntax, or returns the reason it has no
/// translation that matches the same strings.
///
/// The translation answers only whether the pattern matches somewhere in a
/// string. It keeps neither capture groups nor the preference between a greedy
/// and a lazy repetition.
#[doc(hidden)]
pub fn libcudf_regex_pattern(pattern: &str) -> Result<String, &'static str> {
    let hir = regex_syntax::parse(pattern).map_err(|_| "regexp_pattern_must_parse")?;
    let mut translation = Translation::default();
    let positions = translation.write(&hir)?;
    if positions > MAX_POSITIONS {
        return Err("regexp_pattern_must_be_shorter");
    }
    if translation.output.is_empty() {
        // libcudf matches an empty pattern against no string, and SQL against
        // every one. The start of a string exists in every string.
        translation.output.push_str(r"\A");
    }
    Ok(translation.output)
}

#[derive(Default)]
struct Translation {
    output: String,
    class_ranges: usize,
}

impl Translation {
    /// Appends `hir` and returns how many characters and classes it holds.
    fn write(&mut self, hir: &Hir) -> Result<usize, &'static str> {
        match hir.kind() {
            HirKind::Empty => Ok(0),
            HirKind::Literal(literal) => {
                let text = std::str::from_utf8(&literal.0).map_err(|_| "regexp_pattern_must_match_text")?;
                for character in text.chars() {
                    self.write_literal(character)?;
                }
                Ok(text.chars().count())
            },
            HirKind::Class(class) => {
                self.write_class(class)?;
                Ok(1)
            },
            HirKind::Look(Look::Start) => {
                self.output.push_str(r"\A");
                Ok(0)
            },
            // libcudf's `$` also matches before a final line break.
            HirKind::Look(Look::End) => {
                self.output.push_str(r"\Z");
                Ok(0)
            },
            HirKind::Look(_) => Err("regexp_pattern_must_not_use_line_or_word_boundaries"),
            HirKind::Repetition(repetition) => self.write_repetition(repetition),
            HirKind::Capture(capture) => self.write(&capture.sub),
            HirKind::Concat(parts) => parts.iter().try_fold(0, |positions, part| {
                let part_positions = if matches!(innermost(part).kind(), HirKind::Alternation(_)) {
                    self.write_group(part)?
                } else {
                    self.write(part)?
                };
                Ok(positions + part_positions)
            }),
            HirKind::Alternation(branches) => self.write_alternation(branches),
        }
    }

    /// Writes the branches that match something, and makes the choice between
    /// them optional when another branch matches the empty string. libcudf
    /// has no empty branch.
    fn write_alternation(&mut self, branches: &[Hir]) -> Result<usize, &'static str> {
        let is_empty = |branch: &&Hir| matches!(innermost(branch).kind(), HirKind::Empty);
        let has_empty_branch = branches.iter().any(|branch| is_empty(&branch));
        if has_empty_branch {
            self.output.push_str("(?:");
        }
        let mut positions = 0;
        for (index, branch) in branches.iter().filter(|branch| !is_empty(branch)).enumerate() {
            if index > 0 {
                self.output.push('|');
            }
            positions += self.write(branch)?;
        }
        if has_empty_branch {
            if positions == 0 {
                return Err("regexp_pattern_must_not_repeat_an_anchor");
            }
            self.output.push_str(")?");
        }
        Ok(positions)
    }

    fn write_repetition(&mut self, repetition: &Repetition) -> Result<usize, &'static str> {
        let properties = repetition.sub.properties();
        if properties.maximum_len() == Some(0) {
            return Err("regexp_pattern_must_not_repeat_an_anchor");
        }
        // libcudf's matcher does not stop on a loop that consumes nothing.
        if repetition.max.is_none() && properties.minimum_len() == Some(0) {
            return Err("regexp_pattern_must_not_repeat_an_optional_part_without_a_limit");
        }
        let positions = self.write_group(&repetition.sub)?;
        let copies = match (repetition.min, repetition.max) {
            (0, None) => {
                self.output.push('*');
                1
            },
            (1, None) => {
                self.output.push('+');
                1
            },
            (0, Some(1)) => {
                self.output.push('?');
                1
            },
            (min, None) => {
                self.push_bounds(format_args!("{{{min},}}"));
                min as usize + 1
            },
            (min, Some(max)) if min == max => {
                self.push_bounds(format_args!("{{{min}}}"));
                max as usize
            },
            (min, Some(max)) => {
                self.push_bounds(format_args!("{{{min},{max}}}"));
                max as usize
            },
        };
        let positions = positions.saturating_mul(copies);
        if positions > MAX_POSITIONS { Err("regexp_pattern_must_be_shorter") } else { Ok(positions) }
    }

    fn push_bounds(&mut self, bounds: std::fmt::Arguments<'_>) {
        self.output.write_fmt(bounds).expect("writing to a String does not fail");
    }

    fn write_group(&mut self, hir: &Hir) -> Result<usize, &'static str> {
        self.output.push_str("(?:");
        let positions = self.write(hir)?;
        self.output.push(')');
        Ok(positions)
    }

    fn write_literal(&mut self, character: char) -> Result<(), &'static str> {
        if character == '\0' {
            return Err("regexp_pattern_must_not_match_nul");
        }
        if r"\.+*?()|[]{}^$".contains(character) {
            self.output.push('\\');
        }
        self.output.push(character);
        Ok(())
    }

    fn write_class(&mut self, class: &Class) -> Result<(), &'static str> {
        let mut class = match class {
            Class::Unicode(class) => class.clone(),
            Class::Bytes(class) => class.to_unicode_class().ok_or("regexp_pattern_must_match_text")?,
        };
        let reaches_last_character =
            |class: &ClassUnicode| class.ranges().last().is_some_and(|range| range.end() == char::MAX);
        let negated = reaches_last_character(&class);
        if negated {
            class.negate();
        }
        if class.ranges().is_empty() {
            return if negated {
                self.output.push_str("(?s:.)");
                Ok(())
            } else {
                Err("regexp_pattern_must_not_use_an_empty_class")
            };
        }
        self.class_ranges += class.ranges().len();
        if self.class_ranges > MAX_CLASS_RANGES {
            return Err("regexp_pattern_must_use_fewer_character_ranges");
        }
        self.output.push_str(if negated { "[^" } else { "[" });
        for range in class.ranges() {
            self.write_class_member(range.start());
            if range.end() != range.start() {
                self.output.push('-');
                self.write_class_member(range.end());
            }
        }
        self.output.push(']');
        Ok(())
    }

    /// libcudf resolves an escape such as `\n` at the start of a range but not
    /// at its end, so members are written as themselves. NUL would end the
    /// pattern; as the lowest character it is never the end of a range.
    fn write_class_member(&mut self, character: char) {
        match character {
            '\0' => self.output.push_str(r"\x00"),
            '\\' | ']' | '^' | '-' => {
                self.output.push('\\');
                self.output.push(character);
            },
            _ => self.output.push(character),
        }
    }
}

/// `hir` without the capture groups around it.
fn innermost(hir: &Hir) -> &Hir {
    match hir.kind() {
        HirKind::Capture(capture) => innermost(&capture.sub),
        _ => hir,
    }
}

#[cfg(test)]
mod tests {
    use super::libcudf_regex_pattern;

    #[test]
    fn translation_writes_out_what_libcudf_reads_differently() {
        for (pattern, expected) in [
            ("", r"\A"),
            ("^a.b$", "\\Aa[^\n]b\\Z"),
            ("(?s)a.b", "a(?s:.)b"),
            ("(?i)k", "[Kk\u{212a}]"),
            (r"[^a-c\]]", r"[^\]a-c]"),
            (r"a\.b\{", r"a\.b\{"),
            ("(ab|)c", "(?:(?:ab)?)c"),
            ("x(ab|c){2,3}", "x(?:ab|c){2,3}"),
            (r"(?-u:\d)", "[0-9]"),
        ] {
            assert_eq!(libcudf_regex_pattern(pattern).as_deref(), Ok(expected), "{pattern}");
        }
    }

    #[test]
    fn patterns_libcudf_cannot_match_the_same_way_are_rejected() {
        for (pattern, reason) in [
            ("a(", "regexp_pattern_must_parse"),
            (r"\bword\b", "regexp_pattern_must_not_use_line_or_word_boundaries"),
            ("(?m)^a", "regexp_pattern_must_not_use_line_or_word_boundaries"),
            ("(a*b*)*", "regexp_pattern_must_not_repeat_an_optional_part_without_a_limit"),
            ("(^)?a", "regexp_pattern_must_not_repeat_an_anchor"),
            (r"a\x00", "regexp_pattern_must_not_match_nul"),
            ("(abcdef){500}", "regexp_pattern_must_be_shorter"),
            (r"[a&&b]", "regexp_pattern_must_not_use_an_empty_class"),
        ] {
            assert_eq!(libcudf_regex_pattern(pattern), Err(reason), "{pattern}");
        }
    }
}
