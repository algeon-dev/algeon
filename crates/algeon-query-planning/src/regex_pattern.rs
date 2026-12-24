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

use regex_syntax::hir::{Capture, Class, ClassUnicode, Dot, Hir, HirKind, Look, Repetition};

/// Characters and classes a translated pattern may match in sequence, with
/// counted repetitions written out. libcudf keeps state for each of them for
/// every row it evaluates at the same time, and it reads no repetition count
/// above 999.
const MAX_POSITIONS: usize = 999;

/// Character ranges a translated pattern may hold. A Unicode `\w` has about
/// 750.
const MAX_CLASS_RANGES: usize = 4_096;

/// Highest group number libcudf accepts in a replacement template.
const MAX_TEMPLATE_GROUPS: usize = 99;

/// Group number of a whole match.
const WHOLE_MATCH: u32 = 0;

/// Internal group number for the text before the first match.
const TEXT_BEFORE_MATCH: u32 = u32::MAX;

/// Writes `pattern` in libcudf's syntax, or returns the reason it has no
/// translation that matches the same strings.
///
/// The translation has no capture groups.
#[doc(hidden)]
pub fn libcudf_regex_pattern(pattern: &str) -> Result<String, &'static str> {
    let mut translation = Translation::default();
    translation.write_pattern(&parse(pattern)?)?;
    if translation.output.is_empty() {
        // libcudf matches an empty pattern against no string, and SQL against
        // every one. The start of a string exists in every string.
        translation.output.push_str(r"\A");
    }
    Ok(translation.output)
}

/// The arguments with which libcudf's back-reference replacement returns what
/// SQL `REGEXP_REPLACE(text, pattern, replacement)` does.
#[doc(hidden)]
#[derive(Debug, PartialEq, Eq)]
pub struct LibcudfRegexReplacement {
    /// Regular expression that finds the matches to replace.
    pub pattern: String,
    /// Replacement for each match, with groups written as `${1}`.
    pub template: String,
}

/// Writes the pattern and template for `REGEXP_REPLACE`, or returns the
/// reason libcudf has no form with the same result.
///
/// For a first-match replacement, an unanchored pattern is extended to match
/// from the start of the string through its first match. The added part is
/// lazy, so it ends where the leftmost match begins. The template puts the text
/// before the match back.
#[doc(hidden)]
pub fn libcudf_regex_replacement(
    pattern: &str,
    replacement: &str,
    replace_all: bool,
) -> Result<LibcudfRegexReplacement, &'static str> {
    if pattern.is_empty() {
        return Err("regexp_replace_pattern_must_not_be_empty");
    }
    let hir = parse(pattern)?;
    if replace_all && hir.properties().minimum_len() == Some(0) {
        // The engines advance differently after a match that consumes nothing.
        return Err("regexp_replace_global_pattern_must_consume_text");
    }
    let replacement = normalize_posix_groups(replacement)?;
    if !replace_all && datafusion_shortens(pattern, &hir, &replacement) {
        return Err("regexp_replace_pattern_must_not_alternate_at_top_level");
    }
    let mut parts = parse_replacement(&replacement, &hir);

    let matches_only_at_start = hir.properties().look_set_prefix().contains(Look::Start);
    let mut hir = capture(WHOLE_MATCH, hir);
    if !replace_all && !matches_only_at_start {
        parts.insert(0, ReplacementPart::Group(TEXT_BEFORE_MATCH));
        let any_text =
            Hir::repetition(Repetition { min: 0, max: None, greedy: false, sub: Box::new(Hir::dot(Dot::AnyChar)) });
        hir = Hir::concat(vec![Hir::look(Look::Start), capture(TEXT_BEFORE_MATCH, any_text), hir]);
    }

    let mut translation = Translation {
        referenced_groups: parts.iter().filter_map(ReplacementPart::group).collect(),
        ..Translation::default()
    };
    let positions = translation.write_pattern(&hir)?;
    let template = translation.template(&parts, positions)?;
    Ok(LibcudfRegexReplacement { pattern: translation.output, template })
}

fn parse(pattern: &str) -> Result<Hir, &'static str> {
    regex_syntax::parse(pattern).map_err(|_| "regexp_pattern_must_parse")
}

fn capture(index: u32, sub: Hir) -> Hir {
    Hir::capture(Capture { index, name: None, sub: Box::new(sub) })
}

enum ReplacementPart<'a> {
    Text(&'a str),
    Group(u32),
}

impl ReplacementPart<'_> {
    fn group(&self) -> Option<u32> {
        match self {
            Self::Text(_) => None,
            Self::Group(group) => Some(*group),
        }
    }
}

/// DataFusion converts one or two backslashes before a number to `${number}`
/// before it interprets dollar references and escapes.
fn normalize_posix_groups(replacement: &str) -> Result<String, &'static str> {
    let mut normalized = String::with_capacity(replacement.len());
    let mut rest = replacement;
    while let Some(start) = rest.find('\\') {
        let (text, reference) = rest.split_at(start);
        normalized.push_str(text);
        let number_and_rest = [r"\\", r"\"]
            .into_iter()
            .filter_map(|prefix| reference.strip_prefix(prefix))
            .find(|after| after.starts_with(char::is_numeric));
        let Some(number_and_rest) = number_and_rest else {
            let (backslash, after) = reference.split_at(1);
            normalized.push_str(backslash);
            rest = after;
            continue;
        };
        let end = number_and_rest.find(|character: char| !character.is_numeric()).unwrap_or(number_and_rest.len());
        let (number, after) = number_and_rest.split_at(end);
        if !number.is_ascii() {
            return Err("regexp_replace_replacement_must_use_ascii_digits");
        }
        write!(normalized, "${{{number}}}").expect("writing to a String does not fail");
        rest = after;
    }
    normalized.push_str(rest);
    Ok(normalized)
}

/// Interprets dollar references using the Rust `regex` replacement syntax.
fn parse_replacement<'a>(mut rest: &'a str, hir: &Hir) -> Vec<ReplacementPart<'a>> {
    let mut parts = Vec::new();
    while let Some(start) = rest.find('$') {
        let (text, reference) = rest.split_at(start);
        parts.push(ReplacementPart::Text(text));
        let after_dollar = &reference[1..];
        if let Some(after) = after_dollar.strip_prefix('$') {
            parts.push(ReplacementPart::Text("$"));
            rest = after;
        } else if let Some((group, after)) = replacement_reference(after_dollar) {
            let index = group.parse().ok().or_else(|| capture_index(hir, group));
            if let Some(index) = index.filter(|&index| index != TEXT_BEFORE_MATCH) {
                parts.push(ReplacementPart::Group(index));
            }
            rest = after;
        } else {
            parts.push(ReplacementPart::Text("$"));
            rest = after_dollar;
        }
    }
    parts.push(ReplacementPart::Text(rest));
    parts
}

fn replacement_reference(text: &str) -> Option<(&str, &str)> {
    if let Some(braced) = text.strip_prefix('{') {
        return braced.split_once('}');
    }
    let end =
        text.find(|character: char| !(character.is_ascii_alphanumeric() || character == '_')).unwrap_or(text.len());
    (end > 0).then(|| text.split_at(end))
}

fn capture_index(hir: &Hir, name: &str) -> Option<u32> {
    if let HirKind::Capture(capture) = hir.kind()
        && capture.name.as_deref() == Some(name)
    {
        return Some(capture.index);
    }
    hir.kind().subs().iter().find_map(|child| capture_index(child, name))
}

/// Whether DataFusion's shortcut for a replacement of `\1` changes the result.
/// It drops `.*$` from the end of a pattern that starts with `^` and returns
/// group 1 as the whole result, which is wrong when the `^` and the `.*$`
/// belong to different branches of an alternation.
fn datafusion_shortens(pattern: &str, hir: &Hir, replacement: &str) -> bool {
    replacement == "${1}"
        && pattern.starts_with('^')
        && pattern.ends_with(".*$")
        && !matches!(hir.kind(), HirKind::Concat(parts) if matches!(
            (parts.first().map(Hir::kind), parts.last().map(Hir::kind)),
            (Some(HirKind::Look(Look::Start)), Some(HirKind::Look(Look::End)))
        ))
}

/// Splits literal text that cuDF would parse as a back-reference by inserting
/// a reference to the empty group. cuDF parses the template once, so the text
/// on either side joins back together in the output.
fn write_template_literal(literal: &str, empty_group: &str, template: &mut String) -> bool {
    let mut start = 0;
    for (index, marker) in literal.match_indices(['$', '\\']) {
        let after = literal.as_bytes().get(index + 1);
        if (marker == "$" && after == Some(&b'{')) || (marker == "\\" && after.is_some_and(u8::is_ascii_digit)) {
            template.push_str(&literal[start..=index]);
            template.push_str(empty_group);
            start = index + 1;
        }
    }
    template.push_str(&literal[start..]);
    start != 0
}

#[derive(Default)]
struct Translation {
    output: String,
    class_ranges: usize,
    /// Groups of the source pattern to keep. The others do not capture.
    referenced_groups: Vec<u32>,
    /// Kept groups in the order libcudf numbers them, from 1.
    written_groups: Vec<u32>,
}

impl Translation {
    fn write_pattern(&mut self, hir: &Hir) -> Result<usize, &'static str> {
        let positions = self.write(hir)?;
        if positions > MAX_POSITIONS { Err("regexp_pattern_must_be_shorter") } else { Ok(positions) }
    }

    /// Writes a replacement with the group numbers of the output pattern. A
    /// group the pattern lacks, or one that matches only the empty string, adds
    /// no text. The braces separate a number from a digit after it.
    fn template(&mut self, parts: &[ReplacementPart<'_>], positions: usize) -> Result<String, &'static str> {
        let mut template = String::new();
        let mut literal = String::new();
        let empty_group = format!("${{{}}}", self.written_groups.len() + 1);
        let mut used_empty_group = false;
        for part in parts {
            match part {
                ReplacementPart::Text(text) => literal.push_str(text),
                ReplacementPart::Group(group) => {
                    if let Some(index) = self.written_groups.iter().position(|written| written == group) {
                        used_empty_group |= write_template_literal(&literal, &empty_group, &mut template);
                        literal.clear();
                        write!(template, "${{{}}}", index + 1).expect("writing to a String does not fail");
                    }
                },
            }
        }
        used_empty_group |= write_template_literal(&literal, &empty_group, &mut template);
        if template.is_empty() {
            template.push_str(&empty_group);
            used_empty_group = true;
        }
        if self.written_groups.len() + usize::from(used_empty_group) > MAX_TEMPLATE_GROUPS {
            return Err("regexp_replace_replacement_must_use_fewer_groups");
        }
        if used_empty_group {
            // libcudf requires a nonempty template. This optional group cannot
            // capture because nothing follows the end-of-input anchor.
            if positions == MAX_POSITIONS {
                return Err("regexp_pattern_must_be_shorter");
            }
            self.output.push_str(r"(\Zx)?");
        }
        Ok(template)
    }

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
            HirKind::Capture(capture) => self.write_capture(capture),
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

    fn write_capture(&mut self, capture: &Capture) -> Result<usize, &'static str> {
        let captures_text = capture.sub.properties().maximum_len() != Some(0);
        if !captures_text || !self.referenced_groups.contains(&capture.index) {
            return self.write(&capture.sub);
        }
        self.written_groups.push(capture.index);
        self.output.push('(');
        let positions = self.write(&capture.sub)?;
        self.output.push(')');
        Ok(positions)
    }

    /// Writes the branches in order of preference. libcudf has no empty branch,
    /// so an empty one turns the branches before it into an optional choice
    /// that prefers a match, and the branches after it into one that prefers the
    /// empty string.
    fn write_alternation(&mut self, branches: &[Hir]) -> Result<usize, &'static str> {
        let Some(first_empty) = branches.iter().position(is_empty) else {
            return self.write_branches(branches);
        };
        let (before, after) = branches.split_at(first_empty);
        // The first empty branch has already tried what a later one would.
        let after = after.iter().filter(|branch| !is_empty(branch)).collect::<Vec<_>>();
        if after.is_empty() {
            return self.write_optional(before, ")?");
        }
        if before.is_empty() {
            return self.write_optional(after, ")??");
        }
        self.output.push_str("(?:");
        let before_positions = self.write_branches(before)?;
        self.output.push('|');
        let after_positions = self.write_optional(after, ")??")?;
        self.output.push(')');
        Ok(before_positions + after_positions)
    }

    fn write_optional<'a>(
        &mut self,
        branches: impl IntoIterator<Item = &'a Hir>,
        end: &str,
    ) -> Result<usize, &'static str> {
        self.output.push_str("(?:");
        let positions = self.write_branches(branches)?;
        self.output.push_str(end);
        if positions == 0 { Err("regexp_pattern_must_not_repeat_an_anchor") } else { Ok(positions) }
    }

    fn write_branches<'a>(&mut self, branches: impl IntoIterator<Item = &'a Hir>) -> Result<usize, &'static str> {
        let mut positions = 0;
        for (index, branch) in branches.into_iter().enumerate() {
            if index > 0 {
                self.output.push('|');
            }
            positions += self.write(branch)?;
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
        let groups_before = self.written_groups.len();
        let positions = self.write_group(&repetition.sub)?;
        let is_counted = !matches!((repetition.min, repetition.max), (0 | 1, None) | (0, Some(1)));
        if is_counted && self.written_groups.len() > groups_before {
            // libcudf numbers a group again in each copy it writes out.
            return Err("regexp_replace_pattern_must_not_capture_in_a_counted_repetition");
        }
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
        if !repetition.greedy {
            self.output.push('?');
        }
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
        if negated && matches!(class.ranges(), [range] if range.start() == '\n' && range.end() == '\n') {
            // libcudf compares one character for `.` and searches a class.
            self.output.push('.');
            return Ok(());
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

/// Whether `hir` is written as no text at all.
fn is_empty(hir: &Hir) -> bool {
    match hir.kind() {
        HirKind::Empty => true,
        HirKind::Capture(capture) => is_empty(&capture.sub),
        HirKind::Concat(parts) => parts.iter().all(is_empty),
        _ => false,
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
    use super::{LibcudfRegexReplacement, libcudf_regex_pattern, libcudf_regex_replacement};

    #[test]
    fn translation_writes_out_what_libcudf_reads_differently() {
        for (pattern, expected) in [
            ("", r"\A"),
            ("^a.b$", r"\Aa.b\Z"),
            ("(?s)a.b", "a(?s:.)b"),
            ("(?i)k", "[Kk\u{212a}]"),
            (r"[^a-c\]]", r"[^\]a-c]"),
            (r"a\.b\{", r"a\.b\{"),
            ("(ab|)c", "(?:(?:ab)?)c"),
            ("(()()|b)", "(?:b)??"),
            ("(ab||cd)e", "(?:(?:ab|(?:cd)??))e"),
            ("(?:ab)+?c??", "(?:ab)+?(?:c)??"),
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
            ("a{1000}", "regexp_pattern_must_be_shorter"),
            (r"[a&&b]", "regexp_pattern_must_not_use_an_empty_class"),
        ] {
            assert_eq!(libcudf_regex_pattern(pattern), Err(reason), "{pattern}");
        }
    }

    #[test]
    fn replacement_matches_once_and_restores_the_text_before_the_match() {
        const SEARCH: &str = r"\A((?:(?s:.))*?)";
        for (pattern, replacement, expected_pattern, expected_template) in [
            // A pattern that matches only at the start needs no added part.
            (r"^https?://(?:www\.)?([^/]+)/.*$", r"\1", r"\Ahttp(?:s)?://(?:www\.)?((?:[^/])+)/(?:.)*\Z", "${1}"),
            ("(^a|^b)", "x", r"\A[a-b]", "x"),
            ("^a", r"<\0>", r"(\Aa)", "<${1}>"),
            // Any other pattern does.
            ("a", "x", &format!("{SEARCH}a"), "${1}x"),
            ("^a|b", "x", &format!("{SEARCH}(?:\\Aa|b)"), "${1}x"),
            // Only referenced groups capture, and they are numbered again.
            ("(a)(b)", r"\2-\0", &format!("{SEARCH}(a(b))"), "${1}${3}-${2}"),
            // The braces keep a reference apart from the digit after it.
            ("(a)", "5", &format!("{SEARCH}a"), "${1}5"),
            // Two backslashes also refer to a group, and a third one is text.
            ("(a)", r"\\1\\\1\x\", &format!("{SEARCH}(a)"), r"${1}${2}\${2}\x\"),
            // A group that does not exist or holds no text adds nothing.
            ("a()", r"[\1\7\99999999999$4294967295]", &format!("{SEARCH}a"), "${1}[]"),
        ] {
            let actual = libcudf_regex_replacement(pattern, replacement, false);
            let expected = LibcudfRegexReplacement {
                pattern: expected_pattern.to_string(),
                template: expected_template.to_string(),
            };
            assert_eq!(actual, Ok(expected), "{pattern} -> {replacement}");
        }
    }

    #[test]
    fn replacement_translates_dollars_and_deletion() {
        for (pattern, replacement, replace_all, expected_pattern, expected_template) in [
            ("a", "", false, r"\A((?:(?s:.))*?)a", "${1}"),
            ("^a", "", false, r"\Aa(\Zx)?", "${1}"),
            ("^a", r"\1", false, r"\Aa(\Zx)?", "${1}"),
            ("a", "", true, r"a(\Zx)?", "${1}"),
            ("(a)(b)", "$2${1}0$$", true, "(a)(b)", "${2}${1}0$"),
            ("(?<letter>a)", "$letter", true, "(a)", "${1}"),
            ("(a)", "$1a", true, r"a(\Zx)?", "${1}"),
            ("(a)", "$${1}|$1", true, r"(a)(\Zx)?", "$${2}{1}|${1}"),
            ("a", r"\${missing}1", true, r"a(\Zx)?", r"\${1}1"),
            ("a", r"$\1", true, r"a(\Zx)?", "$${1}{1}"),
        ] {
            let actual = libcudf_regex_replacement(pattern, replacement, replace_all);
            let expected = LibcudfRegexReplacement {
                pattern: expected_pattern.to_string(),
                template: expected_template.to_string(),
            };
            assert_eq!(actual, Ok(expected), "{pattern} -> {replacement}, replace_all={replace_all}");
        }
    }

    #[test]
    fn replacements_libcudf_cannot_make_the_same_way_are_rejected() {
        let hundred_groups = "(a)".repeat(100);
        let hundred_references = (1..=100).map(|group| format!(r"\{group} ")).collect::<String>();
        for (pattern, replacement, replace_all, reason) in [
            ("", "x", false, "regexp_replace_pattern_must_not_be_empty"),
            ("a*", "x", true, "regexp_replace_global_pattern_must_consume_text"),
            ("a{999}", "", true, "regexp_pattern_must_be_shorter"),
            ("(a)", "\\\u{0661}", false, "regexp_replace_replacement_must_use_ascii_digits"),
            (&hundred_groups, &hundred_references, false, "regexp_replace_replacement_must_use_fewer_groups"),
            ("(a){2,3}b", r"\1", false, "regexp_replace_pattern_must_not_capture_in_a_counted_repetition"),
            ("^(a)|b.*$", r"\1", false, "regexp_replace_pattern_must_not_alternate_at_top_level"),
            (r"\ba", "x", false, "regexp_pattern_must_not_use_line_or_word_boundaries"),
            ("(a*)*", "x", false, "regexp_pattern_must_not_repeat_an_optional_part_without_a_limit"),
        ] {
            assert_eq!(
                libcudf_regex_replacement(pattern, replacement, replace_all),
                Err(reason),
                "{pattern} -> {replacement}"
            );
        }
        assert!(libcudf_regex_replacement("(a){2,3}b", "x", false).is_ok(), "a group no reference names may repeat");
        assert!(
            libcudf_regex_replacement("^(a)|b.*$", r"\1x", false).is_ok(),
            "DataFusion shortens only for a bare group 1"
        );
    }
}
