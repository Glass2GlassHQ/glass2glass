// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use g2g_core::{AnalyticsMeta, G2gError, NamedTensor, OutputSink, PipelinePacket, TensorMeta};

// an empty name takes the only tensor
pub(crate) fn named_or_only<'t>(tensors: &'t TensorMeta, name: &str) -> Option<&'t NamedTensor> {
    if name.is_empty() {
        tensors.only()
    } else {
        tensors.get(name)
    }
}

// adds what `decode` reads from the tensor of that name to the frame's analytics, and passes on a frame without the tensor
pub(crate) async fn decode_attached_tensor(
    tensor_name: &str,
    packet: PipelinePacket,
    out: &mut dyn OutputSink,
    decode: impl FnOnce(&NamedTensor, &mut AnalyticsMeta) -> Result<(), G2gError>,
) -> Result<(), G2gError> {
    let packet = match packet {
        PipelinePacket::DataFrame(mut frame) => {
            let tensors = frame.meta.get::<TensorMeta>();
            let tensor = tensors.and_then(|tensors| named_or_only(tensors, tensor_name));
            if let Some(tensor) = tensor.cloned() {
                match frame.meta.get_mut::<AnalyticsMeta>() {
                    Some(analytics) => decode(&tensor, analytics)?,
                    None => {
                        let mut analytics = AnalyticsMeta::new();
                        decode(&tensor, &mut analytics)?;
                        frame.meta.attach(analytics);
                    }
                }
            }
            PipelinePacket::DataFrame(frame)
        }
        // The runner's transform arm forwards EOS.
        PipelinePacket::Eos => return Ok(()),
        other => other,
    };
    out.push(packet).await?;
    Ok(())
}
