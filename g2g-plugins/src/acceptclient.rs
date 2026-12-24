// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::time::Duration;
use std::io;

use g2g_core::g2g_warn;
use g2g_core::log::Target;

const RETRY_DELAY: Duration = Duration::from_millis(10);

pub const REQUEST_DEADLINE: Duration = Duration::from_secs(10);

pub async fn accept_client<Client, Accept>(accept: impl Fn() -> Accept) -> Client
where
    Accept: Future<Output = io::Result<Client>>,
{
    let mut reported = false;
    loop {
        match accept().await {
            Ok(client) => return client,
            Err(error) if !reported => {
                reported = true;
                g2g_warn!(
                    &Target::category("accept"),
                    "accept failed, trying again: {error}"
                );
            }
            Err(_) => {}
        }
        // linux fails every accept at once until a descriptor is free
        tokio::time::sleep(RETRY_DELAY).await;
    }
}
