// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use crate::annexb::BitReader;

const LISTS_4X4: usize = 6;
const LISTS_8X8: usize = 6;

// 4:4:4 codes an 8x8 list per chroma plane, the other formats code luma only
pub(crate) fn h264_coded_8x8_lists(chroma_format_idc: u32) -> usize {
    if chroma_format_idc == 3 {
        LISTS_8X8
    } else {
        2
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H264CodedScalingList<const N: usize> {
    // the flag is 0, so H.264 table 7-2 picks another list
    NotCoded,
    // `UseDefaultScalingMatrixFlag`
    UseDefault,
    // weights in zig-zag order
    Weights([u8; N]),
}

// the scaling lists of one SPS or PPS (H.264 7.3.2.1.1.1), 8x8 lists alternate intra and inter
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H264CodedScalingLists {
    pub lists_4x4: [H264CodedScalingList<16>; LISTS_4X4],
    pub lists_8x8: [H264CodedScalingList<64>; LISTS_8X8],
}

pub(crate) fn read_h264_scaling_lists(
    br: &mut BitReader<'_>,
    coded_8x8_lists: usize,
) -> Option<H264CodedScalingLists> {
    let mut lists = H264CodedScalingLists {
        lists_4x4: [H264CodedScalingList::NotCoded; LISTS_4X4],
        lists_8x8: [H264CodedScalingList::NotCoded; LISTS_8X8],
    };
    for list in &mut lists.lists_4x4 {
        *list = read_scaling_list(br)?;
    }
    for list in &mut lists.lists_8x8[..coded_8x8_lists] {
        *list = read_scaling_list(br)?;
    }
    Some(lists)
}

fn read_scaling_list<const N: usize>(br: &mut BitReader<'_>) -> Option<H264CodedScalingList<N>> {
    if br.read_bit()? == 0 {
        return Some(H264CodedScalingList::NotCoded);
    }
    let mut weights = [0; N];
    let mut last_scale = 8;
    for index in 0..N {
        let delta_scale = br.read_se()?;
        if !(-128..=127).contains(&delta_scale) {
            return None;
        }
        let next_scale = (i32::from(last_scale) + delta_scale).rem_euclid(256) as u8;
        if next_scale == 0 {
            if index == 0 {
                return Some(H264CodedScalingList::UseDefault);
            }
            weights[index..].fill(last_scale);
            break;
        }
        weights[index] = next_scale;
        last_scale = next_scale;
    }
    Some(H264CodedScalingList::Weights(weights))
}

#[cfg(any(
    all(
        any(target_os = "linux", target_os = "windows"),
        feature = "vulkan-video"
    ),
    all(target_os = "windows", feature = "d3d12-decode")
))]
pub(crate) use resolved::*;

#[cfg(any(
    all(
        any(target_os = "linux", target_os = "windows"),
        feature = "vulkan-video"
    ),
    all(target_os = "windows", feature = "d3d12-decode")
))]
mod resolved {
    use super::*;
    use crate::h264parse::{H264Pps, H264Sps};

    // H.264 tables 7-3 and 7-4, in zig-zag order
    const DEFAULT_4X4_INTRA: [u8; 16] = [
        6, 13, 13, 20, 20, 20, 28, 28, 28, 28, 32, 32, 32, 37, 37, 42,
    ];
    const DEFAULT_4X4_INTER: [u8; 16] = [
        10, 14, 14, 20, 20, 20, 24, 24, 24, 24, 27, 27, 27, 30, 30, 34,
    ];
    const DEFAULT_8X8_INTRA: [u8; 64] = [
        6, 10, 10, 13, 11, 13, 16, 16, 16, 16, 18, 18, 18, 18, 18, 23, 23, 23, 23, 23, 23, 25, 25,
        25, 25, 25, 25, 25, 27, 27, 27, 27, 27, 27, 27, 27, 29, 29, 29, 29, 29, 29, 29, 31, 31, 31,
        31, 31, 31, 33, 33, 33, 33, 33, 36, 36, 36, 36, 38, 38, 38, 40, 40, 42,
    ];
    const DEFAULT_8X8_INTER: [u8; 64] = [
        9, 13, 13, 15, 13, 15, 17, 17, 17, 17, 19, 19, 19, 19, 19, 21, 21, 21, 21, 21, 21, 22, 22,
        22, 22, 22, 22, 22, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27,
        27, 27, 27, 28, 28, 28, 28, 28, 30, 30, 30, 30, 32, 32, 32, 33, 33, 35,
    ];

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct H264ScalingLists {
        pub(crate) lists_4x4: [[u8; 16]; LISTS_4X4],
        pub(crate) lists_8x8: [[u8; 64]; LISTS_8X8],
    }

    const DEFAULT_LISTS: H264ScalingLists = H264ScalingLists {
        lists_4x4: [
            DEFAULT_4X4_INTRA,
            DEFAULT_4X4_INTRA,
            DEFAULT_4X4_INTRA,
            DEFAULT_4X4_INTER,
            DEFAULT_4X4_INTER,
            DEFAULT_4X4_INTER,
        ],
        lists_8x8: [
            DEFAULT_8X8_INTRA,
            DEFAULT_8X8_INTER,
            DEFAULT_8X8_INTRA,
            DEFAULT_8X8_INTER,
            DEFAULT_8X8_INTRA,
            DEFAULT_8X8_INTER,
        ],
    };

    // `previous_list` maps a list to the one it copies when it is not coded, `None` for `fallback`'s
    fn resolve<const N: usize>(
        coded: &[H264CodedScalingList<N>; 6],
        defaults: &[[u8; N]; 6],
        fallback: &[[u8; N]; 6],
        previous_list: fn(usize) -> Option<usize>,
    ) -> [[u8; N]; 6] {
        let mut lists = *fallback;
        for (index, list) in coded.iter().enumerate() {
            lists[index] = match list {
                H264CodedScalingList::Weights(weights) => *weights,
                H264CodedScalingList::UseDefault => defaults[index],
                H264CodedScalingList::NotCoded => match previous_list(index) {
                    Some(previous) => lists[previous],
                    None => fallback[index],
                },
            };
        }
        lists
    }

    impl H264CodedScalingLists {
        // H.264 table 7-2, `fallback` is the default lists (rule set A) or the SPS's (rule set B)
        fn resolve(&self, fallback: &H264ScalingLists) -> H264ScalingLists {
            H264ScalingLists {
                lists_4x4: resolve(
                    &self.lists_4x4,
                    &DEFAULT_LISTS.lists_4x4,
                    &fallback.lists_4x4,
                    |index| (index % 3 != 0).then(|| index - 1),
                ),
                lists_8x8: resolve(
                    &self.lists_8x8,
                    &DEFAULT_LISTS.lists_8x8,
                    &fallback.lists_8x8,
                    |index| index.checked_sub(2),
                ),
            }
        }
    }

    pub(crate) fn h264_sps_scaling_lists(sps: &H264Sps) -> Option<H264ScalingLists> {
        let coded = sps.scaling_lists.as_ref()?;
        Some(coded.resolve(&DEFAULT_LISTS))
    }

    // `None` when `pps` codes no lists, so the SPS's apply
    pub(crate) fn h264_pps_scaling_lists(sps: &H264Sps, pps: &H264Pps) -> Option<H264ScalingLists> {
        let coded = pps.scaling_lists.as_ref()?;
        let fallback = h264_sps_scaling_lists(sps);
        Some(coded.resolve(fallback.as_ref().unwrap_or(&DEFAULT_LISTS)))
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::h264parse::{extract_h264_parameter_sets, H264ParameterSets};

        const SPS_WEIGHT: u8 = 20;
        const PPS_WEIGHT: u8 = 40;

        fn uncoded() -> H264CodedScalingLists {
            H264CodedScalingLists {
                lists_4x4: [H264CodedScalingList::NotCoded; LISTS_4X4],
                lists_8x8: [H264CodedScalingList::NotCoded; LISTS_8X8],
            }
        }

        fn parameter_sets() -> H264ParameterSets {
            let stream = include_bytes!("../tests/fixtures/h264_320x192.h264");
            extract_h264_parameter_sets(stream).expect("an SPS and a PPS")
        }

        #[test]
        fn an_sps_fills_uncoded_lists_from_the_defaults_and_the_list_before() {
            let mut sets = parameter_sets();
            assert_eq!(h264_sps_scaling_lists(&sets.sps), None);
            let mut coded = uncoded();
            coded.lists_4x4[1] = H264CodedScalingList::Weights([SPS_WEIGHT; 16]);
            coded.lists_4x4[4] = H264CodedScalingList::UseDefault;
            sets.sps.scaling_lists = Some(coded);
            let lists = h264_sps_scaling_lists(&sets.sps).expect("lists");
            assert_eq!(
                lists.lists_4x4,
                [
                    DEFAULT_4X4_INTRA,
                    [SPS_WEIGHT; 16],
                    [SPS_WEIGHT; 16],
                    DEFAULT_4X4_INTER,
                    DEFAULT_4X4_INTER,
                    DEFAULT_4X4_INTER,
                ]
            );
            assert_eq!(lists.lists_8x8, DEFAULT_LISTS.lists_8x8);
            assert_eq!(h264_pps_scaling_lists(&sets.sps, &sets.pps), None);
        }

        #[test]
        fn a_pps_fills_uncoded_lists_from_the_sps_when_it_has_any() {
            let mut sets = parameter_sets();
            let mut coded = uncoded();
            coded.lists_8x8[1] = H264CodedScalingList::Weights([PPS_WEIGHT; 64]);
            sets.pps.scaling_lists = Some(coded);
            let without_sps_lists =
                h264_pps_scaling_lists(&sets.sps, &sets.pps).expect("PPS lists");
            assert_eq!(without_sps_lists.lists_4x4, DEFAULT_LISTS.lists_4x4);
            assert_eq!(without_sps_lists.lists_8x8[0], DEFAULT_8X8_INTRA);

            let mut coded = uncoded();
            coded.lists_4x4[0] = H264CodedScalingList::Weights([SPS_WEIGHT; 16]);
            coded.lists_8x8[0] = H264CodedScalingList::Weights([SPS_WEIGHT; 64]);
            sets.sps.scaling_lists = Some(coded);
            let lists = h264_pps_scaling_lists(&sets.sps, &sets.pps).expect("PPS lists");
            assert_eq!(lists.lists_4x4[..3], [[SPS_WEIGHT; 16]; 3]);
            assert_eq!(lists.lists_4x4[3], DEFAULT_4X4_INTER);
            assert_eq!(lists.lists_8x8[..2], [[SPS_WEIGHT; 64], [PPS_WEIGHT; 64]]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annexb::BitWriter;

    const CODED_8X8_LISTS_420: usize = 2;

    // delta_scale values, coded behind a present flag of 1, `None` codes a flag of 0
    fn coded_lists(lists: &[Option<&[i32]>]) -> Option<H264CodedScalingLists> {
        let mut writer = BitWriter::default();
        for list in lists {
            writer.write_bit(u32::from(list.is_some()));
            for &delta_scale in list.unwrap_or_default() {
                let magnitude = delta_scale.unsigned_abs();
                writer.write_ue(2 * magnitude - u32::from(delta_scale > 0));
            }
        }
        writer.write_bit(1);
        writer.align_to_byte();
        let bytes = writer.into_bytes();
        read_h264_scaling_lists(&mut BitReader::new(&bytes), CODED_8X8_LISTS_420)
    }

    // the first weight, a rise of one, then the end of the list
    const SHORT_LIST: &[i32] = &[2, 1, -11];
    const SHORT_LIST_START: [u8; 3] = [10, 11, 11];
    const DEFAULT_LIST: &[i32] = &[-8];

    #[test]
    fn a_list_that_ends_early_repeats_its_last_weight() {
        let lists = coded_lists(&[
            Some(SHORT_LIST),
            Some(DEFAULT_LIST),
            None,
            None,
            None,
            None,
            None,
            Some(SHORT_LIST),
        ])
        .expect("the lists parse");
        let H264CodedScalingList::Weights(weights) = lists.lists_4x4[0] else {
            panic!("list 0 codes weights: {:?}", lists.lists_4x4[0]);
        };
        assert_eq!(weights[..3], SHORT_LIST_START);
        assert!(weights[3..].iter().all(|&weight| weight == 11));
        assert_eq!(lists.lists_4x4[1], H264CodedScalingList::UseDefault);
        assert_eq!(lists.lists_4x4[2], H264CodedScalingList::NotCoded);
        assert_eq!(lists.lists_8x8[0], H264CodedScalingList::NotCoded);
        assert!(matches!(
            lists.lists_8x8[1],
            H264CodedScalingList::Weights(_)
        ));
    }

    #[test]
    fn an_out_of_range_delta_or_a_truncated_list_fails_the_parse() {
        assert_eq!(coded_lists(&[Some(&[200])]), None);
        assert_eq!(coded_lists(&[Some(&[1, 1])]), None);
    }
}
