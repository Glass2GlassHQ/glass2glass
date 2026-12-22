// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::vec::Vec;

use std::fs::File;
use std::io::Write;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::watch;

use crate::httprequest::HttpRequest;
use crate::httpserver::{
    response_head, write_chunk, BodyLength, FilePublisher, PublishedFile, Status, LAST_CHUNK,
};

#[derive(Debug, Clone, Copy)]
pub(crate) struct FileGrowth {
    length: u64,
    complete: bool,
}

pub(crate) type GrowthReceiver = watch::Receiver<FileGrowth>;

// a published file still being written, sent to each client in HTTP chunks as it grows
#[derive(Debug)]
pub(crate) struct GrowingFile {
    file: File,
    growth: watch::Sender<FileGrowth>,
}

impl GrowingFile {
    pub(crate) fn append(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.file.write_all(bytes)?;
        self.growth
            .send_modify(|growth| growth.length += bytes.len() as u64);
        Ok(())
    }
}

impl FilePublisher {
    // a request for `name` is held until it is published
    pub(crate) fn expect(&self, name: &str, segment_duration_ms: u64) {
        self.names()
            .expected
            .insert(name.into(), segment_duration_ms);
    }

    pub(crate) fn publish_growing(
        &self,
        name: &str,
        path: &str,
        content_type: &'static str,
    ) -> std::io::Result<GrowingFile> {
        let file = File::create(path)?;
        let (growth, receiver) = watch::channel(FileGrowth {
            length: 0,
            complete: false,
        });
        self.insert_file(
            name,
            PublishedFile {
                path: path.into(),
                content_type,
                live_edge: None,
                growth: Some(receiver),
            },
        );
        Ok(GrowingFile { file, growth })
    }

    pub(crate) fn complete(&self, name: &str, file: GrowingFile) {
        if let Some(published) = self.names().files.get_mut(name) {
            published.growth = None;
        }
        file.growth.send_modify(|growth| growth.complete = true);
    }
}

// a Range is ignored, as RFC 9110 14.2 allows, since the file's length is not known yet
pub(crate) async fn send(
    stream: &mut TcpStream,
    request: &HttpRequest,
    file: &PublishedFile,
    mut growth: GrowthReceiver,
) -> std::io::Result<()> {
    // tcp holds a small write back until the one before it is acknowledged, which a client can delay by 40 ms
    stream.set_nodelay(true)?;
    let head = response_head(Status::Ok, Some(file.content_type), BodyLength::Chunked);
    stream.write_all(&head).await?;
    if request.method == "HEAD" {
        return Ok(());
    }
    let mut opened = tokio::fs::File::open(&file.path).await?;
    let mut sent = 0u64;
    let mut chunk = Vec::new();
    loop {
        let FileGrowth { length, complete } = *growth.borrow_and_update();
        if length > sent {
            chunk.clear();
            (&mut opened)
                .take(length - sent)
                .read_to_end(&mut chunk)
                .await?;
            write_chunk(stream, &chunk).await?;
            sent = length;
        }
        if complete {
            return stream.write_all(LAST_CHUNK).await;
        }
        // the writer stopped before the file was whole, and a missing last chunk marks the body as cut short
        if growth.changed().await.is_err() {
            return Ok(());
        }
    }
}
