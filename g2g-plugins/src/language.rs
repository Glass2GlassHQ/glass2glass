// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::string::{String, ToString};

pub(crate) fn select_by_language<'a, T>(
    entries: &'a [T],
    language: impl Fn(&T) -> Option<&str>,
    wanted: &str,
) -> Option<&'a T> {
    let wanted = with_two_letter_code(wanted.trim());
    if wanted.is_empty() {
        return None;
    }
    let find = |matches: fn(&str, &str) -> bool| {
        entries.iter().find(|entry| {
            language(entry).is_some_and(|listed| matches(&with_two_letter_code(listed), &wanted))
        })
    };
    find(|listed, wanted| listed == wanted).or_else(|| find(is_regional_form))
}

fn is_regional_form(listed: &str, wanted: &str) -> bool {
    listed
        .strip_prefix(wanted)
        .is_some_and(|rest| rest.starts_with('-'))
}

fn with_two_letter_code(tag: &str) -> String {
    let tag = tag.to_ascii_lowercase();
    let primary = tag.split('-').next().unwrap_or_default();
    match TWO_LETTER_CODES.iter().find(|(three, _)| *three == primary) {
        Some((three, two)) => two.to_string() + &tag[three.len()..],
        None => tag,
    }
}

// ISO 639-2 has two codes for 20 languages, like fra and fre for French
const TWO_LETTER_CODES: &[(&str, &str)] = &[
    ("aar", "aa"),
    ("abk", "ab"),
    ("ave", "ae"),
    ("afr", "af"),
    ("aka", "ak"),
    ("amh", "am"),
    ("arg", "an"),
    ("ara", "ar"),
    ("asm", "as"),
    ("ava", "av"),
    ("aym", "ay"),
    ("aze", "az"),
    ("bak", "ba"),
    ("bel", "be"),
    ("bul", "bg"),
    ("bis", "bi"),
    ("bam", "bm"),
    ("ben", "bn"),
    ("bod", "bo"),
    ("tib", "bo"),
    ("bre", "br"),
    ("bos", "bs"),
    ("cat", "ca"),
    ("che", "ce"),
    ("cha", "ch"),
    ("cos", "co"),
    ("cre", "cr"),
    ("ces", "cs"),
    ("cze", "cs"),
    ("chu", "cu"),
    ("chv", "cv"),
    ("cym", "cy"),
    ("wel", "cy"),
    ("dan", "da"),
    ("deu", "de"),
    ("ger", "de"),
    ("div", "dv"),
    ("dzo", "dz"),
    ("ewe", "ee"),
    ("ell", "el"),
    ("gre", "el"),
    ("eng", "en"),
    ("epo", "eo"),
    ("spa", "es"),
    ("est", "et"),
    ("eus", "eu"),
    ("baq", "eu"),
    ("fas", "fa"),
    ("per", "fa"),
    ("ful", "ff"),
    ("fin", "fi"),
    ("fij", "fj"),
    ("fao", "fo"),
    ("fra", "fr"),
    ("fre", "fr"),
    ("fry", "fy"),
    ("gle", "ga"),
    ("gla", "gd"),
    ("glg", "gl"),
    ("grn", "gn"),
    ("guj", "gu"),
    ("glv", "gv"),
    ("hau", "ha"),
    ("heb", "he"),
    ("hin", "hi"),
    ("hmo", "ho"),
    ("hrv", "hr"),
    ("hat", "ht"),
    ("hun", "hu"),
    ("hye", "hy"),
    ("arm", "hy"),
    ("her", "hz"),
    ("ina", "ia"),
    ("ind", "id"),
    ("ile", "ie"),
    ("ibo", "ig"),
    ("iii", "ii"),
    ("ipk", "ik"),
    ("ido", "io"),
    ("isl", "is"),
    ("ice", "is"),
    ("ita", "it"),
    ("iku", "iu"),
    ("jpn", "ja"),
    ("jav", "jv"),
    ("kat", "ka"),
    ("geo", "ka"),
    ("kon", "kg"),
    ("kik", "ki"),
    ("kua", "kj"),
    ("kaz", "kk"),
    ("kal", "kl"),
    ("khm", "km"),
    ("kan", "kn"),
    ("kor", "ko"),
    ("kau", "kr"),
    ("kas", "ks"),
    ("kur", "ku"),
    ("kom", "kv"),
    ("cor", "kw"),
    ("kir", "ky"),
    ("lat", "la"),
    ("ltz", "lb"),
    ("lug", "lg"),
    ("lim", "li"),
    ("lin", "ln"),
    ("lao", "lo"),
    ("lit", "lt"),
    ("lub", "lu"),
    ("lav", "lv"),
    ("mlg", "mg"),
    ("mah", "mh"),
    ("mri", "mi"),
    ("mao", "mi"),
    ("mkd", "mk"),
    ("mac", "mk"),
    ("mal", "ml"),
    ("mon", "mn"),
    ("mar", "mr"),
    ("msa", "ms"),
    ("may", "ms"),
    ("mlt", "mt"),
    ("mya", "my"),
    ("bur", "my"),
    ("nau", "na"),
    ("nob", "nb"),
    ("nde", "nd"),
    ("nep", "ne"),
    ("ndo", "ng"),
    ("nld", "nl"),
    ("dut", "nl"),
    ("nno", "nn"),
    ("nor", "no"),
    ("nbl", "nr"),
    ("nav", "nv"),
    ("nya", "ny"),
    ("oci", "oc"),
    ("oji", "oj"),
    ("orm", "om"),
    ("ori", "or"),
    ("oss", "os"),
    ("pan", "pa"),
    ("pli", "pi"),
    ("pol", "pl"),
    ("pus", "ps"),
    ("por", "pt"),
    ("que", "qu"),
    ("roh", "rm"),
    ("run", "rn"),
    ("ron", "ro"),
    ("rum", "ro"),
    ("rus", "ru"),
    ("kin", "rw"),
    ("san", "sa"),
    ("srd", "sc"),
    ("snd", "sd"),
    ("sme", "se"),
    ("sag", "sg"),
    ("sin", "si"),
    ("slk", "sk"),
    ("slo", "sk"),
    ("slv", "sl"),
    ("smo", "sm"),
    ("sna", "sn"),
    ("som", "so"),
    ("sqi", "sq"),
    ("alb", "sq"),
    ("srp", "sr"),
    ("ssw", "ss"),
    ("sot", "st"),
    ("sun", "su"),
    ("swe", "sv"),
    ("swa", "sw"),
    ("tam", "ta"),
    ("tel", "te"),
    ("tgk", "tg"),
    ("tha", "th"),
    ("tir", "ti"),
    ("tuk", "tk"),
    ("tgl", "tl"),
    ("tsn", "tn"),
    ("ton", "to"),
    ("tur", "tr"),
    ("tso", "ts"),
    ("tat", "tt"),
    ("twi", "tw"),
    ("tah", "ty"),
    ("uig", "ug"),
    ("ukr", "uk"),
    ("urd", "ur"),
    ("uzb", "uz"),
    ("ven", "ve"),
    ("vie", "vi"),
    ("vol", "vo"),
    ("wln", "wa"),
    ("wol", "wo"),
    ("xho", "xh"),
    ("yid", "yi"),
    ("yor", "yo"),
    ("zha", "za"),
    ("zho", "zh"),
    ("chi", "zh"),
    ("zul", "zu"),
];

#[cfg(test)]
mod tests {
    use super::*;

    fn selected<'a>(listed: &'a [&'a str], wanted: &str) -> Option<&'a str> {
        select_by_language(listed, |language| Some(*language), wanted).copied()
    }

    #[test]
    fn two_and_three_letter_codes_match() {
        for french in ["fr", "fra", "fre", "FRA"] {
            for wanted in ["fr", "fra", "fre", "FR"] {
                assert_eq!(selected(&["en", french], wanted), Some(french));
            }
        }
        assert_eq!(selected(&["en", "fil"], "fi"), None);
        assert_eq!(selected(&["en", "fra"], ""), None);
    }

    #[test]
    fn a_plain_language_is_taken_before_a_regional_form() {
        assert_eq!(selected(&["fr-CA", "fra"], "fr"), Some("fra"));
        assert_eq!(selected(&["en", "fr-CA"], "fra"), Some("fr-CA"));
        assert_eq!(selected(&["fr-FR", "fra-CA"], "fr-ca"), Some("fra-CA"));
        assert_eq!(selected(&["fra"], "fr-CA"), None);
    }
}
