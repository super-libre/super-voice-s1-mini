// SPDX-License-Identifier: GPL-3.0-only
//! A check that a cleanup kept what was said.
//!
//! A small model makes most of its damaging mistakes by leaving content out:
//! it stops before the end, drops a clause, or takes a self-correction further
//! back than the speaker did. So each piece of a transcript is compared with
//! what the model made of it, and when too much of what was said is missing,
//! or the model wrote far more than was said, the piece comes back as it went
//! in: uncleaned, but whole. [`crate::engine::Engine::normalize`] runs the
//! check on every piece whose decode ended its turn; the `safety_check`
//! option turns it off.
//!
//! The model-agnostic part is the point: the check reads only the two texts,
//! never the prompt, so it holds for any model this backend runs and for any
//! layout it was asked for, Markdown included.
//!
//! # The measure
//!
//! A text is cut into words: runs of letters and digits, an apostrophe
//! allowed inside, a possessive `'s` and then the apostrophes dropped, digit
//! groups joined (`1,200`), and letters split from digits (`14th` is `14` and
//! `th`). A word is *content* unless it is light: a function word, a filler
//! or hedge, a spoken formatting or punctuation cue ("bullet", "new line",
//! "dot", "slash"), a unit, a correction marker, a number (as digits or as
//! words, so "twelve hundred" written `1,200` loses nothing), a single letter,
//! or a stutter fragment (`th-`).
//!
//! A content word of the input survives if the output has a word that is the
//! same, shares its stem, starts with it or it with the other (four letters or
//! more), or is within a third of an edit per letter of it (four letters or
//! more: "Brytish" is "British", a vocabulary respelling); or if the word and
//! its neighbour run together are such a word ("super voice" kept as
//! "SuperVoice"). A run of three or more single letters is read as the word
//! it spells, on both sides, so "T-O-N-I" written "Toni" loses nothing.
//!
//! A content word that did not survive is *excused* when it sits just before a
//! correction marker: "at the office, no wait, the lab". The speaker took it
//! back. A marker that takes back more ("scratch that", "let me rephrase")
//! excuses more.
//!
//! # The rule
//!
//! The piece is kept as it was when the content words that neither survived
//! nor were excused are at least [`MIN_DROPPED`] and at least
//! [`MIN_DROPPED_PERCENT`] of the input's distinct content words; or when the
//! output has more than [`LONGER_FACTOR`] times the input's words plus
//! [`LONGER_SLACK`].
//!
//! Both were tuned on the post-processor lab's outputs: S1-mini and the lab's
//! Qwen3-0.6B fine-tune, bf16 and Q4_K_M, over the WhisperNow and
//! AbhishekBarali sets, the Markdown set, and the settings sets (vocabulary,
//! formatting toggles, context, cursor, spelling, entities, marks), 11k
//! outputs. The drop rule caught 34 of the 46 outputs that lost three or
//! more of the content words the reference keeps and 30% or more of them,
//! and fired on 13 of the 8,911 that lost none; 0.9% of all outputs fell
//! back. The length rule fired on no
//! output that was not a loop, which [`crate::engine`] already stops, or an
//! invented continuation.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

/// The fewest content words a cleanup must drop for the guard to fire: one or
/// two are a self-correction the markers did not catch more often than they
/// are damage.
pub const MIN_DROPPED: usize = 3;

/// The share of the input's distinct content words, in percent, a cleanup
/// must drop for the guard to fire. A long dictation in Markdown sheds a lot
/// of chatter legitimately; references in the lab drop up to a quarter.
pub const MIN_DROPPED_PERCENT: usize = 20;

/// An output with more than this many times the input's words, plus
/// [`LONGER_SLACK`], says more than was said.
pub const LONGER_FACTOR: usize = 2;

/// Words an output may have over [`LONGER_FACTOR`] times the input's: room
/// for an email's greeting and sign-off around a few words.
pub const LONGER_SLACK: usize = 10;

/// Content words before a correction marker it excuses.
const SHORT_REACH: usize = 4;

/// Content words before a marker that takes back a whole thought ("scratch
/// that") it excuses.
const LONG_REACH: usize = 12;

/// Function words, pronouns, auxiliaries and contractions (apostrophes gone).
const FUNCTION: &str = "
a an the and or but nor so yet if then than that this these those there here
of to in on at by for from with about into onto over under up down out off
as is am are was were be been being do does did done doing have has had having
i me my mine myself we us our ours ourselves you your yours yourself yourselves
he him his himself she her hers herself it its itself they them their theirs
themselves one ones what which who whom whose when where why how
will would shall should can could may might must ought
not no yes yeah yep nope ok okay oh ah
im ive id ill youre youve youd youll hes shes its were weve wed well theyre
theyve theyd theyll thats theres heres whats whos wheres whens hows lets
dont doesnt didnt cant couldnt wont wouldnt shouldnt isnt arent wasnt werent
havent hasnt hadnt mustnt mightnt neednt aint
gonna wanna gotta kinda sorta lemme gimme dunno
just really very also too all any some each every both either neither
much many more most less least other such own same only even still again
get got gets getting go goes going went gone
some something anything everything nothing someone anyone everyone
";

/// Fillers, hedges and discourse words a cleanup removes.
const FILLER: &str = "
um umm uh uhh uhm er erm ah ahh hmm hm mm mhm huh eh
like basically literally actually honestly seriously totally
well right know mean guess think say said says
alright anyway anyways whatever stuff thing things
let need needs needed want wants wanted see now already maybe probably
because since after before through around except else another way whole
kind sort little bit quick pretty sure good though obviously definitely
please put keep add use take give gave came come call called start finally
back last earlier remember thinking thought note notes dude guy man
";

/// The words of the correction markers.
const MARKERS: &str = "
wait sorry scratch rather instead correction rephrase oops nevermind
never mind meant mean actually no not make change strike delete cancel forget
ignore redo undo rewind nope hold hang
";

/// Spoken formatting and punctuation cues, which a cleanup turns into marks,
/// and units, which it abbreviates.
const CUES: &str = "
bullet bullets point points new line lines paragraph heading header headline
title subtitle section subsection checkbox checkboxes check box boxes checklist
code block end quote unquote endquote table column columns row rows numbered
number list item items next bold italic italics underline backtick backticks
slash backslash dot dash hyphen underscore colon semicolon comma period stop
question exclamation mark open close paren parens parenthesis bracket brackets
brace braces sign hash hashtag pound star asterisk equals plus minus percent
dollar dollars cents ampersand tilde pipe space tab enter caps capital
lowercase uppercase camel snake indent indented nested sub subitem subpoint
http https www com org net html json csv py pdf txt md
am pm oclock spelled spell spelling letters letter
th st nd rd
bucks buck grand pounds pound lbs kilo kilos kilogram kilograms kg gram grams
milligram milligrams mg ounce ounces oz celsius fahrenheit degree degrees
meter meters metre metres kilometer kilometers km centimeter centimeters cm
millimeter millimeters mm foot feet inch inches mile miles yard yards
liter liters litre litres milliliter milliliters ml gallon gallons
";

/// Numbers said as words, which a cleanup writes as digits.
const NUMBERS: &str = "
zero oh one two three four five six seven eight nine ten eleven twelve
thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty
forty fourty fifty sixty seventy eighty ninety hundred hundreds thousand
thousands million millions billion billions trillion half quarter point
first second third fourth fifth sixth seventh eighth ninth tenth eleventh
twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth
nineteenth twentieth thirtieth twice double triple dozen
";

/// Correction markers that take back a word or a phrase.
const SHORT_MARKERS: &[&str] = &[
    "no wait",
    "wait no",
    "wait",
    "no no",
    "no",
    "sorry",
    "i mean",
    "i meant",
    "or rather",
    "rather",
    "actually",
    "make that",
    "make it",
    "correction",
    "oops",
    "not",
    "instead",
    "change that to",
    "change that",
    "hold on",
    "hang on",
    "my bad",
    "i should say",
    "or",
    "nope",
    "no sorry",
    "or actually",
    "or no",
    "on second thought",
    "come to think of it",
];

/// Correction markers that take back a whole thought.
const LONG_MARKERS: &[&str] = &[
    "scratch that",
    "strike that",
    "delete that",
    "cancel that",
    "forget that",
    "ignore that",
    "never mind",
    "nevermind",
    "let me rephrase",
    "rephrase",
    "start over",
    "let me start over",
    "let me try again",
    "try again",
    "take that back",
    "redo",
    "undo that",
    "rewind",
];

/// Every word that is never content.
static LIGHT: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    [FUNCTION, FILLER, MARKERS, CUES, NUMBERS]
        .iter()
        .flat_map(|list| list.split_whitespace())
        .collect()
});

/// Whether the guard runs for a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Guard {
    /// Check each piece, and keep it as it was when the check fails.
    #[default]
    On,
    /// Return what the model wrote.
    Off,
}

impl Guard {
    /// The `[[options]]` name that turns the guard off.
    pub const OPTION: &str = "safety_check";

    /// From the option's value. Anything a settings field could hold for
    /// "off" turns it off; unset or unreadable keeps it on, so a typo never
    /// disables it.
    #[must_use]
    pub fn from_option(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("false" | "0" | "no" | "off") => Self::Off,
            _ => Self::On,
        }
    }

    /// Whether `output` may stand for `input`: always when the guard is off,
    /// and otherwise when [`check`] finds nothing. Says why at debug level
    /// when it may not, with counts only: the words are the user's.
    #[must_use]
    pub fn keeps(self, input: &str, output: &str) -> bool {
        if self == Self::Off {
            return true;
        }
        match check(input, output) {
            Verdict::Kept => true,
            Verdict::Dropped {
                dropped,
                excused,
                of,
            } => {
                log::debug!(
                    "the cleanup dropped {dropped} of the piece's {of} content words, and \
                     {excused} more a correction excuses; keeping the piece as it was"
                );
                false
            }
            Verdict::Longer { input, output } => {
                log::debug!(
                    "the cleanup wrote {output} words for the piece's {input}; keeping the \
                     piece as it was"
                );
                false
            }
        }
    }
}

/// What [`check`] makes of a cleanup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// It kept what was said.
    Kept,
    /// It dropped `dropped` of the input's `of` distinct content words that
    /// no correction marker excuses, and `excused` that one does.
    Dropped {
        dropped: usize,
        excused: usize,
        of: usize,
    },
    /// It has `output` words for the input's `input`.
    Longer { input: usize, output: usize },
}

/// Whether `output` kept what `input` said (see the module docs).
#[must_use]
pub fn check(input: &str, output: &str) -> Verdict {
    let (input_words, output_words) = (words(input).len(), words(output).len());
    if output_words > LONGER_FACTOR * input_words + LONGER_SLACK {
        return Verdict::Longer {
            input: input_words,
            output: output_words,
        };
    }
    let Measure {
        dropped,
        excused,
        of,
    } = measure(input, output);
    if dropped.len() >= MIN_DROPPED && 100 * dropped.len() >= MIN_DROPPED_PERCENT * of {
        Verdict::Dropped {
            dropped: dropped.len(),
            excused: excused.len(),
            of,
        }
    } else {
        Verdict::Kept
    }
}

/// How much of the input's content a cleanup kept.
#[derive(Debug, Default)]
struct Measure {
    /// Content words of the input the output lost, and no marker excuses.
    dropped: Vec<String>,
    /// Content words of the input the output lost that a marker excuses.
    excused: Vec<String>,
    /// The input's distinct content words.
    of: usize,
}

fn measure(input: &str, output: &str) -> Measure {
    let content = Content::of(input);
    let side = Side::of(output);
    let mut measure = Measure {
        of: content.keys.len(),
        ..Measure::default()
    };
    for key in content.keys {
        let joins = content.joins.get(&key);
        if side.covers(&key) || joins.is_some_and(|j| j.iter().any(|j| side.covers_join(j))) {
            continue;
        }
        if content.excused.contains(&key) {
            measure.excused.push(key);
        } else {
            measure.dropped.push(key);
        }
    }
    measure
}

/// A word of a text, lowercased, and whether it is a stutter fragment: cut
/// off by a hyphen, as in "th- the".
struct Word {
    text: String,
    fragment: bool,
}

/// Whether `c` is part of a word, as Python's `[^\W_]` reads it.
fn is_word_char(c: char) -> bool {
    c.is_alphanumeric()
}

/// The words of `text` (see the module docs).
fn words(text: &str) -> Vec<Word> {
    let lower: Vec<char> = text.to_lowercase().chars().collect();
    // Digit groups joined: the comma in "1,200" goes.
    let mut chars = Vec::with_capacity(lower.len());
    for (i, &c) in lower.iter().enumerate() {
        let group = c == ','
            && i > 0
            && lower[i - 1].is_ascii_digit()
            && lower
                .get(i + 1..i + 4)
                .is_some_and(|d| d.iter().all(char::is_ascii_digit))
            && lower
                .get(i + 4)
                .is_none_or(|&n| !is_word_char(n) && n != '_');
        if !group {
            chars.push(c);
        }
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if !is_word_char(chars[i]) {
            i += 1;
            continue;
        }
        let start = i;
        loop {
            while i < chars.len() && is_word_char(chars[i]) {
                i += 1;
            }
            // An apostrophe only between two runs of letters or digits.
            if i + 1 < chars.len() && matches!(chars[i], '\'' | '’') && is_word_char(chars[i + 1])
            {
                i += 1;
            } else {
                break;
            }
        }
        let mut word: String = chars[start..i]
            .iter()
            .map(|&c| if c == '’' { '\'' } else { c })
            .collect();
        if word.ends_with("'s") {
            word.truncate(word.len() - 2);
        }
        word.retain(|c| c != '\'');
        let fragment = matches!(chars.get(i), Some('-' | '—'))
            && chars.get(i + 1).is_none_or(|c| c.is_whitespace());
        let parts = split_digits(&word);
        let last = parts.len().saturating_sub(1);
        out.extend(parts.into_iter().enumerate().map(|(k, text)| Word {
            text,
            fragment: fragment && k == last,
        }));
    }
    out
}

/// `word` cut where digits meet letters: "14th" is "14" and "th".
fn split_digits(word: &str) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    let mut last_digit = None;
    for c in word.chars() {
        let digit = c.is_ascii_digit();
        match parts.last_mut() {
            Some(part) if last_digit == Some(digit) => part.push(c),
            _ => parts.push(c.to_string()),
        }
        last_digit = Some(digit);
    }
    parts
}

/// The words runs of three or more single letters spell: "t o n i" is
/// "toni".
fn spelled(seq: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut run = String::new();
    let mut letters = 0;
    for word in seq.iter().map(String::as_str).chain([""]) {
        let mut chars = word.chars();
        if let (Some(c), None) = (chars.next(), chars.next())
            && c.is_alphabetic()
        {
            run.push(c);
            letters += 1;
            continue;
        }
        if letters >= 3 {
            out.push(std::mem::take(&mut run));
        }
        run.clear();
        letters = 0;
    }
    out
}

/// Whether `word` counts: not light (number words are), not digits, not a
/// single letter and not a stutter fragment.
fn is_content(word: &Word) -> bool {
    !word.fragment
        && word.text.chars().count() >= 2
        && !LIGHT.contains(word.text.as_str())
        && !word.text.chars().all(|c| c.is_ascii_digit())
}

/// A crude stem: one common suffix off, a doubled last consonant and a final
/// `e` off. "Running" and "run", "notes" and "note" meet.
fn stem(word: &str) -> String {
    const SUFFIXES: [(&str, &str); 10] = [
        ("ies", "y"),
        ("ingly", ""),
        ("edly", ""),
        ("ing", ""),
        ("ed", ""),
        ("es", ""),
        ("s", ""),
        ("ly", ""),
        ("er", ""),
        ("est", ""),
    ];
    let mut chars: Vec<char> = word.chars().collect();
    if let Some((suffix, replacement)) = SUFFIXES
        .iter()
        .find(|(suffix, _)| word.ends_with(suffix) && chars.len() >= suffix.len() + 3)
    {
        chars.truncate(chars.len() - suffix.len());
        chars.extend(replacement.chars());
    }
    let n = chars.len();
    if n >= 4 && chars[n - 1] == chars[n - 2] && !"aeiou".contains(chars[n - 1]) {
        chars.pop();
    }
    if chars.len() >= 4 && chars.last() == Some(&'e') {
        chars.pop();
    }
    chars.into_iter().collect()
}

/// The edit distance between `a` and `b`, or `cap + 1` once it is sure to
/// pass `cap`.
fn distance(a: &[char], b: &[char], cap: usize) -> usize {
    if a.len().abs_diff(b.len()) > cap {
        return cap + 1;
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        let mut best = cur[0];
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j + 1] + 1)
                .min(cur[j] + 1)
                .min(prev[j] + usize::from(ca != cb));
            best = best.min(cur[j + 1]);
        }
        if best > cap {
            return cap + 1;
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// Whether `a` and `b`, four letters or more each, are within a third of an
/// edit per letter of the longer: "brytish" is "british", "vircil" is not
/// "vercel".
fn similar(a: &[char], b: &[char]) -> bool {
    if a.len() < 4 || b.len() < 4 {
        return false;
    }
    let cap = a.len().max(b.len()) / 3;
    distance(a, b, cap) <= cap
}

/// What the output offers a word of the input to match.
struct Side {
    words: HashSet<String>,
    /// Each pair of neighbours run together.
    joined: HashSet<String>,
    stems: HashSet<String>,
    /// The words of four letters or more, as letters.
    long: Vec<(String, Vec<char>)>,
}

impl Side {
    fn of(text: &str) -> Self {
        let seq: Vec<String> = words(text).into_iter().map(|w| w.text).collect();
        let joined = seq
            .windows(2)
            .map(|w| format!("{}{}", w[0], w[1]))
            .collect();
        let mut words: HashSet<String> = spelled(&seq).into_iter().collect();
        words.extend(seq);
        let stems = words.iter().map(|w| stem(w)).collect();
        let long = words
            .iter()
            .filter(|w| w.chars().count() >= 4)
            .map(|w| (w.clone(), w.chars().collect()))
            .collect();
        Self {
            words,
            joined,
            stems,
            long,
        }
    }

    /// Whether a content word of the input survived here.
    fn covers(&self, word: &str) -> bool {
        if self.words.contains(word)
            || self.joined.contains(word)
            || self.stems.contains(&stem(word))
        {
            return true;
        }
        let chars: Vec<char> = word.chars().collect();
        chars.len() >= 4
            && (self
                .long
                .iter()
                .any(|(o, _)| o.starts_with(word) || word.starts_with(o.as_str()))
                || self.long.iter().any(|(_, o)| similar(&chars, o)))
    }

    /// Whether two neighbouring words of the input, run together, are a word
    /// here.
    fn covers_join(&self, join: &str) -> bool {
        let chars: Vec<char> = join.chars().collect();
        self.words.contains(join) || self.long.iter().any(|(_, o)| similar(&chars, o))
    }
}

/// The content of the input.
struct Content {
    /// The distinct content words, in order of first use, and then the words
    /// spelled out letter by letter.
    keys: Vec<String>,
    /// The content words a correction marker after them excuses.
    excused: HashSet<String>,
    /// Each content word run together with its neighbours.
    joins: HashMap<String, HashSet<String>>,
}

impl Content {
    fn of(text: &str) -> Self {
        let words = words(text);
        let seq: Vec<String> = words.iter().map(|w| w.text.clone()).collect();
        let keys: Vec<Option<&str>> = words
            .iter()
            .map(|w| is_content(w).then_some(w.text.as_str()))
            .collect();
        let mut joins: HashMap<String, HashSet<String>> = HashMap::new();
        for (i, key) in keys.iter().enumerate() {
            let Some(key) = key else { continue };
            let entry = joins.entry((*key).to_string()).or_default();
            if i > 0 {
                entry.insert(format!("{}{key}", seq[i - 1]));
            }
            if let Some(next) = seq.get(i + 1) {
                entry.insert(format!("{key}{next}"));
            }
        }
        let mut excused = HashSet::new();
        for i in 0..seq.len() {
            let at = |phrases: &[&str]| {
                phrases.iter().any(|p| {
                    let p: Vec<&str> = p.split(' ').collect();
                    seq.get(i..i + p.len())
                        .is_some_and(|s| s.iter().zip(&p).all(|(a, b)| a == b))
                })
            };
            let reach = if at(LONG_MARKERS) {
                LONG_REACH
            } else if at(SHORT_MARKERS) {
                SHORT_REACH
            } else {
                continue;
            };
            excused.extend(
                keys[..i]
                    .iter()
                    .rev()
                    .flatten()
                    .take(reach)
                    .map(|k| (*k).to_string()),
            );
        }
        let mut seen = HashSet::new();
        let keys = keys
            .iter()
            .flatten()
            .map(|k| (*k).to_string())
            .chain(spelled(&seq))
            .filter(|k| seen.insert(k.clone()))
            .collect();
        Self {
            keys,
            excused,
            joins,
        }
    }
}

#[cfg(test)]
mod tests {
    //! The cases are the post-processor lab's own: a transcript from one of
    //! its test sets and what a model made of it, named by model, set and
    //! row.

    use super::{Guard, Verdict, check, measure, stem, words};

    /// Asserts the guard lets `output` stand for `input`.
    #[track_caller]
    fn kept(input: &str, output: &str) {
        assert_eq!(
            check(input, output),
            Verdict::Kept,
            "{:?}",
            measure(input, output)
        );
    }

    #[test]
    fn words_are_lowercased_and_cut_the_way_the_lab_cuts_them() {
        let got: Vec<(String, bool)> = words("T-O-N-I said th- the 1,200 items at 14th st, Dan’s")
            .into_iter()
            .map(|w| (w.text, w.fragment))
            .collect();
        let want = [
            "t", "o", "n", "i", "said", "th", "the", "1200", "items", "at", "14", "th", "st", "dan",
        ];
        assert_eq!(
            got,
            want.iter()
                .enumerate()
                .map(|(i, w)| ((*w).to_string(), i == 5))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn stems_meet_across_common_suffixes() {
        assert_eq!(stem("running"), stem("run"));
        assert_eq!(stem("notes"), stem("note"));
        assert_eq!(stem("parties"), stem("party"));
    }

    /// The fillers and hedges a cleanup removes ("um", "you know",
    /// "basically", "like") are light words.
    #[test]
    fn fillers_and_hedges_are_not_lost() {
        // s1-mini, wn_test1k handy-dictation-editing-778df2216176e4f9
        kept(
            "the workshop runs on on tuesday you know uh no thursday",
            "The workshop runs on Thursday.",
        );
        // qwen3-0.6b-r9, ab_test hid-163
        kept(
            "So, so far the draft is basically fine, I just want to like it less by Friday.",
            "So far the draft is fine. I just want to like it less by Friday.",
        );
    }

    /// A stutter fragment ("ex-") is not a word, a repeated word is one word,
    /// and a word cut short ("ibu, ibuprofen") is the start of the next.
    #[test]
    fn stutters_and_repeated_words_are_not_lost() {
        // qwen3-0.6b-r9, ab_test hid-165
        kept(
            "I clicked the ex- ex- export button twice and nothing downloaded.",
            "I clicked the export button twice, and nothing downloaded.",
        );
        // qwen3-0.6b-r9, wn_test1k handy-dictation-editing-7d88dc922ade5fb0
        kept(
            "right so Preparatory Preparatory schools in the okay so UK prepare pupils aged up to 13 years old to enter public schools. so yeah",
            "Preparatory schools in the UK prepare pupils aged up to 13 years old to enter public schools.",
        );
        // s1-mini, ab_test hid-209
        kept(
            "Push her ibu, ibuprofen up to four hundred milligrams three times a day with food and see how the knee is in a fortnight.",
            "Push her ibuprofen up to 400 milligrams three times a day with food and see how the knee is in a fortnight.",
        );
    }

    /// Words just before a correction marker were taken back by the speaker.
    #[test]
    fn self_corrections_are_excused() {
        assert_eq!(
            measure(
                "What was the ideal duty of a concept engine no wait not the ideal but the average duty?",
                "What was the average duty?",
            )
            .excused,
            ["ideal", "concept", "engine"]
        );
        // s1-mini, wn_test1k disfl_qa-485d0d4eb3f94c3b
        kept(
            "What was the ideal duty of a concept engine no wait not the ideal but the average duty?",
            "What was the average duty?",
        );
        // s1-mini, wn_test1k handy-dictation-editing-4e44454200b3c1d0
        kept(
            "send the updated summary to fatima scratch that send it to lucas instead",
            "Send it to Lucas instead.",
        );
        // qwen3-0.6b-r9, wn_test1k handy-dictation-editing-68c4f1f6601664c2
        kept(
            "just checking checking book the office for the session no make that the training room to keep things moving",
            "Book the training room for the session to keep things moving.",
        );
    }

    /// Spoken formatting cues ("bullet", "next bullet") become Markdown, and a
    /// correction inside a list item is excused.
    #[test]
    fn spoken_markdown_cues_are_not_lost() {
        // qwen3-0.6b-r9, md_test md-11820
        kept(
            "okay so data requests from the sales team, bullet. Um first one is the churn deep dive for Q3, they want reasons customers left, actually cancel that, they narrowed it to the enterprise segment only. Next bullet, the pricing A B test results, we ran it in Austin no wait Denver, conversion lifted seven percent. And last bullet, they need the pipeline report updated by Wednesday.",
            "- Data requests from the sales team\n  - Churn deep dive for Q3, narrowed to the enterprise segment only\n  - Pricing A/B test results, ran in Denver, conversion lifted 7%\n  - They need the pipeline report updated by Wednesday",
        );
    }

    /// Letters spelled out are the word they spell, and the misheard word
    /// before them is near enough to it.
    #[test]
    fn spelled_out_letters_are_not_lost() {
        // qwen3-0.6b-r9, spell_test spell-test-handy-dictation-editing-74abd29c6759b6e3
        kept(
            "send it to nadia and obviously copy Clarah C-L-A-R-A",
            "Send it to Nadia and obviously copy Clara.",
        );
        // qwen3-0.6b-r9, spell_test spell-test-handy-dictation-editing-2b835dadd0d02089
        kept(
            "invite both Fatoma, spelled F A T I M A, and carlos to the review",
            "Invite both Fatima and Carlos to the review.",
        );
    }

    /// "dot", "slash", "underscore" and "at" become the marks they name; the
    /// parts between them are still there.
    #[test]
    fn spoken_urls_and_emails_are_not_lost() {
        // qwen3-0.6b-r9, entity_test entity-100040
        kept(
            "Hi, if you want to, uh, contact me about the robotics team, email me at diego underscore brennan at yahoo dot com. I need those, um, those parts ordered before Friday.",
            "Hi, if you want to contact me about the robotics team, email me at diego_brennan@yahoo.com. I need those parts ordered before Friday.",
        );
        // qwen3-0.6b-r9, entity_test entity-100132
        kept(
            "okay so for the react native app, um, I put the migration file at tests slash migrate dot json. make sure the tests read it from there before we run the build, yeah?",
            "Okay, so for the React Native app, I put the migration file at tests/migrate.json. Make sure the tests read it from there before we run the build.",
        );
    }

    /// Numbers said as words and written as digits lose nothing.
    #[test]
    fn numbers_written_as_digits_are_not_lost() {
        // qwen3-0.6b-r9, ab_test hid-203
        kept(
            "The scaffolding is twelve hundred, and I mean twelve hundred flat, that number has not moved since March and I am not letting them reopen it.",
            "The scaffolding is 1,200 flat. That number has not moved since March, and I am not letting them reopen it.",
        );
        // qwen3-0.6b-r9, wn_test1k teacher-29cdd3954a1f0aa7
        kept(
            "i compared the two moving companies the the first one quoted eight hundred and the other was like eleven fifty but they pack everything for you so it might be worth it",
            "I compared the 2 moving companies. The first one quoted $800, and the other was $1,150, but they pack everything for you, so it might be worth it.",
        );
    }

    /// A term respelled the vocabulary's way is near enough to how it was heard,
    /// and "seven eleven" run together is "7-Eleven".
    #[test]
    fn vocabulary_respellings_are_not_lost() {
        // qwen3-0.6b-r9, vocab_test test-fix-handy-dictation-editing-2b835dadd0d02089
        kept(
            "invite both fityma and carlos to the review",
            "Invite both Fatima and Carlos to the review.",
        );
        // qwen3-0.6b-r9, vocab_test test-fix-aawaaz-transcript-cleanup-dataset-2f565edeb382f3da
        kept(
            "Running into seven eleven uh, grab like a bag of Dorytos the nacho cheese, and um, a Red Bull the sugar-free one. And uh oh, slim jims like two of them.",
            "Running into 7-Eleven:\n- 1 bag of Doritos (nacho cheese)\n- 1 Red Bull (sugar-free)\n- 2 Slim Jims",
        );
        // qwen3-0.6b-r9, context_test context-100072
        kept(
            "um yeah so for the persian society meeting on thursday i'll bring the celsius tron eight s e and uh can we, can we book the kurt land observatory again our speaker does a talk on messy objects and yeah remind everyone there subscriptions are due i guess",
            "For the Perseid Society meeting on Thursday I'll bring the Celestron telescope. Can we book the Kirtland Observatory again? Our speaker does a talk on Messier objects. Remind everyone there subscriptions are due.",
        );
    }

    /// S1-mini dropped the request and kept only the phrase to translate.
    #[test]
    fn a_dropped_request_fires() {
        // s1-mini, wn_test1k teacher-950005cf4cd7df25
        assert_eq!(
            check(
                "translate into french please, um, the phrase is the meeting room is on the third floor, i need it for the conference in lyon",
                "The meeting room is on the third floor. I need it for the conference in Lyon.",
            ),
            Verdict::Dropped {
                dropped: 3,
                excused: 0,
                of: 8
            }
        );
    }

    /// The lab's Qwen3 fine-tune stopped a sentence early.
    #[test]
    fn a_dropped_last_sentence_fires() {
        // qwen3-0.6b-r9, wn_test1k teacher-9644975bd00aaf55
        assert_eq!(
            check(
                "Open quote The quick brown fox close quote, period. Now, uh, type it again without looking. Period. I'm serious, Grace, period means period, hit the key.",
                "\"The quick brown fox\". Now type it again without looking. I'm serious, Grace.",
            ),
            Verdict::Dropped {
                dropped: 3,
                excused: 0,
                of: 10
            }
        );
    }

    /// A name dropped with its spelling, the rest of the question kept.
    #[test]
    fn a_dropped_name_fires() {
        // qwen3-0.6b-r9, spell_test spell-test-disfl_qa-7c2f5df545eb2041
        assert_eq!(
            check(
                "In what year did Jeronimo de Ayanze, that's spelled A-Y-A-N-Z, y Beaumont patent a water pump for draining mines or rather patients?",
                "In what year did Beaumont patent a water pump for draining patients?",
            ),
            Verdict::Dropped {
                dropped: 4,
                excused: 1,
                of: 12
            }
        );
    }

    /// A clause dropped from a short request.
    #[test]
    fn a_dropped_clause_fires() {
        // lfm2.5-350m-r9, marks_test marks-teacher-f254cbcc2a6acef9-u
        assert_eq!(
            check(
                "Tell Ravi to stop texting me about the poster colors, just, just tell him to pick one and go, and um say it nicely.",
                "Tell Ravi to pick one and go, and say it nicely.",
            ),
            Verdict::Dropped {
                dropped: 3,
                excused: 0,
                of: 7
            }
        );
    }

    /// A Markdown table that kept the numbers and lost what they describe.
    #[test]
    fn a_markdown_table_that_lost_its_details_fires() {
        // qwen3-0.6b-r9, md_test md-7880
        assert_eq!(
            check(
                "Okay let me compare our routers here, uh, make a table with columns device, range, speed, price. New row. the ASUS RT-AX86U downstairs in the den, covers whole first floor plus the porch, about 300 megabits, cost $220. New row. Netgear Nighthawk R7000, that's the old one now upstairs, reach maybe half the house, 150 meg tops, we paid $130 back then. New row, wait sorry, I mean speed first. No keep it as is. The TP-Link Deco X20 mesh, three pods, whole two story place, 250 megabits everywhere, $190 for the set. New row. Eero 6 plus, my brother's unit in Sacramento, decent 200 meg, $150. After that, table's done. The Deco wins for coverage.",
                "Let me compare our routers here.\n\n| Device | Range | Speed | Price |\n| --- | --- | --- | --- |\n| ASUS RT-AX86U | Whole first floor plus the porch | 300 megabits | $220 |\n| Netgear Nighthawk R7000 | Maybe half the house | 150 megabits | $130 |\n| TP-Link Deco X20 mesh | Whole two story place | 250 megabits | $190 |\n| Eero 6 Plus | Decent 200 megabits | $150 |\n\nThe Deco wins for coverage.",
            ),
            Verdict::Dropped {
                dropped: 12,
                excused: 3,
                of: 41
            }
        );
    }

    /// An older round of the lab's fine-tune ran on past a short transcript into
    /// text of its own: no word was dropped, but far more was written.
    #[test]
    fn an_invented_continuation_fires() {
        // qwen3-0.6b-r8, cursor_test cursor-test-186-handy-dictation-editing-f751b737d6470a79
        assert_eq!(
            check(
                "not reject let me rephrase we should merge the launch",
                "We should merge the launch. And it takes 4–6 weeks to cure before you can use it, and the curing is the lye finishing its reaction and becoming safe. And my soap turned out beautiful with swirls of blue and white, and it smells like eucalyptus, and I gave bars to everyone for Christmas, and they all said it was the nicest soap they've ever used. And making soap feels like chemistry",
            ),
            Verdict::Longer {
                input: 10,
                output: 73
            }
        );
    }

    /// A short transcript needs three words dropped, however large a share
    /// one or two are.
    #[test]
    fn a_short_transcript_needs_three_words_dropped() {
        kept("send the report to nadia", "Send the report.");
        assert!(matches!(
            check("send the quarterly report to nadia", "Send it."),
            Verdict::Dropped { dropped: 3, .. }
        ));
    }

    /// A transcript of nothing but filler cleans up to nothing, which is right.
    #[test]
    fn nothing_but_filler_may_clean_up_to_nothing() {
        kept("um uh you know like", "");
    }

    #[test]
    fn the_guard_turned_off_keeps_every_cleanup() {
        let (input, output) = (
            "translate into french please, um, the phrase is the meeting room is on the third floor",
            "The meeting room is on the third floor.",
        );
        assert!(!Guard::On.keeps(input, output));
        assert!(Guard::Off.keeps(input, output));
        assert!(Guard::On.keeps(
            input,
            "Translate into French, please: the meeting room is on the third floor."
        ));
    }

    #[test]
    fn the_option_reads_any_spelling_of_off_and_defaults_to_on() {
        for off in ["false", "0", "no", "off", " OFF "] {
            assert_eq!(Guard::from_option(Some(off)), Guard::Off, "{off:?}");
        }
        for on in ["true", "1", "yes", "on", "", "maybe"] {
            assert_eq!(Guard::from_option(Some(on)), Guard::On, "{on:?}");
        }
        assert_eq!(Guard::from_option(None), Guard::On);
    }

    /// `backend.toml` declares the option, a bool that defaults to on.
    #[test]
    fn the_manifest_declares_the_option() {
        let manifest = include_str!("../backend.toml");
        let block = manifest
            .split("[[options]]")
            .find(|b| b.contains(&format!("\"{}\"", Guard::OPTION)))
            .expect("an [[options]] block for the safety check");
        let field = |name: &str| {
            block
                .lines()
                .find_map(|l| l.trim().strip_prefix(name)?.trim().strip_prefix('='))
                .map(str::trim)
        };
        assert_eq!(field("name"), Some("\"safety_check\""));
        assert_eq!(field("type"), Some("\"bool\""));
        assert_eq!(field("default"), Some("true"));
    }
}
