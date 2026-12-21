// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::String;

use g2g_core::frame::Frame;
use g2g_core::runtime::SourceLoop;
use g2g_core::{
    Caps, CapsConstraint, CapsSet, ConfigureOutcome, FrameTiming, G2gError, HardwareError,
    OutputSink, PipelinePacket,
};

use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::{ReadableStreamDefaultReader, Response};

use crate::webutil::{global_scope, read_next};

#[derive(Debug)]
pub struct WebHttpSrc {
    url: String,
    caps: Caps,
    configured: bool,
}

impl WebHttpSrc {
    pub fn new(url: impl Into<String>, caps: Caps) -> Self {
        Self {
            url: url.into(),
            caps,
            configured: false,
        }
    }
}

impl SourceLoop for WebHttpSrc {
    type RunFuture<'a>
        = Pin<Box<dyn Future<Output = Result<u64, G2gError>> + 'a>>
    where
        Self: 'a;

    type CapsFuture<'a>
        = core::future::Ready<Result<Caps, G2gError>>
    where
        Self: 'a;

    fn intercept_caps<'a>(&'a mut self) -> Self::CapsFuture<'a> {
        core::future::ready(Ok(self.caps.clone()))
    }

    fn caps_constraint<'a>(
        &'a mut self,
    ) -> impl Future<Output = Result<CapsConstraint<'a>, G2gError>> + 'a {
        core::future::ready(Ok(CapsConstraint::Produces(CapsSet::one(
            self.caps.clone(),
        ))))
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn run<'a>(&'a mut self, out: &'a mut dyn OutputSink) -> Self::RunFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            let hw = |_| G2gError::Hardware(HardwareError::Other);
            let scope = global_scope().ok_or(G2gError::Hardware(HardwareError::Other))?;
            let response: Response = JsFuture::from(scope.fetch(&self.url))
                .await
                .map_err(hw)?
                .dyn_into()
                .map_err(hw)?;
            if !response.ok() {
                return Err(G2gError::Hardware(HardwareError::Other));
            }
            let body = response
                .body()
                .ok_or(G2gError::Hardware(HardwareError::Other))?;
            let reader: ReadableStreamDefaultReader = body
                .get_reader()
                .dyn_into()
                .map_err(|_| G2gError::Hardware(HardwareError::Other))?;

            let mut sequence = 0u64;
            while let Some(chunk) = read_next(&reader).await? {
                let bytes = chunk.dyn_into::<js_sys::Uint8Array>().map_err(hw)?.to_vec();
                let frame = Frame::from_system_bytes(bytes, FrameTiming::default(), sequence);
                sequence += 1;
                out.push(PipelinePacket::DataFrame(frame)).await?;
            }
            out.push(PipelinePacket::Eos).await?;
            Ok(sequence)
        })
    }
}
