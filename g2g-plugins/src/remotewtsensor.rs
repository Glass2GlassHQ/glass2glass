// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::sync::Arc;
use alloc::vec::Vec;

use std::sync::Mutex;
use std::time::Instant;

use tokio::sync::{broadcast, watch};

use g2g_core::clock::ClockSync;
use g2g_core::wire::WireError;

use crate::arrivalstamp::SenderTimelineShift;
use crate::datagrammessage::{
    check_message_len, lock, DatagramMessageTooLong, DatagramOutbox, NewestReceived, NewestUnsent,
    ReceivedMessage,
};

const KEPT_READINGS: usize = 256;

const PTS_LEN: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SensorReading {
    pub sensor: u16,
    // on the receiving pipeline's timeline, like the pts of the video frames
    pub pts_ns: u64,
    pub bytes: Vec<u8>,
}

#[derive(Debug)]
enum CaptureTime {
    At(Instant),
    Pts(u64),
}

#[derive(Debug)]
struct CapturedReading {
    captured: CaptureTime,
    bytes: Vec<u8>,
}

#[derive(Debug, Default)]
pub(crate) struct SensorOutbox {
    clock_sync: watch::Sender<Option<ClockSync>>,
    unsent: NewestUnsent<CapturedReading>,
}

impl SensorOutbox {
    pub(crate) fn set_clock_sync(&self, sync: ClockSync) {
        self.clock_sync.send_replace(Some(sync));
    }
}

impl DatagramOutbox for SensorOutbox {
    async fn wait_for_unsent(&self) {
        self.clock_sync
            .subscribe()
            .wait_for(Option::is_some)
            .await
            .expect("the sender is in self");
        self.unsent.wait().await;
    }

    fn take_tagged(&self, tag: u8) -> Vec<Vec<u8>> {
        let clock_sync = self.clock_sync.borrow();
        let Some(sync) = clock_sync.as_ref() else {
            return Vec::new();
        };
        let running_ns = sync.now_ns().saturating_sub(sync.base_time());
        self.unsent
            .take()
            .into_iter()
            .filter_map(|unsent| {
                let reading = &unsent.message;
                let pts_ns = match reading.captured {
                    CaptureTime::Pts(pts_ns) => pts_ns,
                    // a reading captured before the pipeline started has no pts
                    CaptureTime::At(captured_at) => {
                        let age_ns = u64::try_from(captured_at.elapsed().as_nanos()).ok()?;
                        running_ns.checked_sub(age_ns)?
                    }
                };
                let mut tagged = unsent.tagged_header(tag, PTS_LEN + reading.bytes.len());
                tagged.extend_from_slice(&pts_ns.to_le_bytes());
                tagged.extend_from_slice(&reading.bytes);
                Some(tagged)
            })
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct SensorSender {
    outbox: Arc<SensorOutbox>,
}

impl SensorSender {
    pub fn send(
        &self,
        sensor: u16,
        captured_at: Instant,
        bytes: &[u8],
    ) -> Result<(), DatagramMessageTooLong> {
        self.replace(sensor, CaptureTime::At(captured_at), bytes)
    }

    pub(crate) fn send_at_pts(
        &self,
        sensor: u16,
        pts_ns: u64,
        bytes: &[u8],
    ) -> Result<(), DatagramMessageTooLong> {
        self.replace(sensor, CaptureTime::Pts(pts_ns), bytes)
    }

    fn replace(
        &self,
        sensor: u16,
        captured: CaptureTime,
        bytes: &[u8],
    ) -> Result<(), DatagramMessageTooLong> {
        check_message_len(bytes)?;
        let bytes = bytes.to_vec();
        self.outbox
            .unsent
            .replace(sensor, CapturedReading { captured, bytes });
        Ok(())
    }
}

pub(crate) fn sensor_sender(outbox: &Arc<SensorOutbox>) -> SensorSender {
    let outbox = outbox.clone();
    SensorSender { outbox }
}

#[derive(Debug)]
pub(crate) struct SensorInbox {
    // None until the first video frame sets it
    timeline_offset_ns: Mutex<Option<i128>>,
    readings: broadcast::Sender<SensorReading>,
}

impl Default for SensorInbox {
    fn default() -> Self {
        Self {
            timeline_offset_ns: Mutex::new(None),
            readings: broadcast::Sender::new(KEPT_READINGS),
        }
    }
}

impl SensorInbox {
    pub(crate) fn set_timeline_offset(&self, offset_ns: i128) {
        *lock(&self.timeline_offset_ns) = Some(offset_ns);
    }
}

#[derive(Debug)]
pub struct SensorReceiver {
    readings: broadcast::Receiver<SensorReading>,
}

impl SensorReceiver {
    // None once the source is dropped
    pub async fn recv(&mut self) -> Option<SensorReading> {
        loop {
            match self.readings.recv().await {
                Ok(reading) => return Some(reading),
                Err(broadcast::error::RecvError::Lagged(_)) => {}
                Err(broadcast::error::RecvError::Closed) => return None,
            }
        }
    }
}

pub(crate) fn sensor_receiver(inbox: &SensorInbox) -> SensorReceiver {
    let readings = inbox.readings.subscribe();
    SensorReceiver { readings }
}

#[derive(Debug)]
pub(crate) struct SensorIntake {
    inbox: Option<Arc<SensorInbox>>,
    newest: NewestReceived,
}

impl SensorIntake {
    pub(crate) fn new(inbox: Option<Arc<SensorInbox>>) -> Self {
        Self {
            inbox,
            newest: NewestReceived::default(),
        }
    }

    pub(crate) fn receive(&mut self, encoded: &[u8]) -> Result<(), WireError> {
        let message = ReceivedMessage::decode(encoded)?;
        let (sender_pts_ns, bytes) = message
            .body
            .split_first_chunk::<PTS_LEN>()
            .ok_or(WireError::Truncated)?;
        let Some(inbox) = &self.inbox else {
            return Ok(());
        };
        if !self.newest.accept(&message) {
            return Ok(());
        }
        let Some(offset_ns) = *lock(&inbox.timeline_offset_ns) else {
            return Ok(());
        };
        let reading = SensorReading {
            sensor: message.id,
            pts_ns: SenderTimelineShift::shifted_ns(u64::from_le_bytes(*sender_pts_ns), offset_ns),
            bytes: bytes.to_vec(),
        };
        // the send fails when the application dropped its receiver
        let _ = inbox.readings.send(reading);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datagrammessage::MAX_DATAGRAM_MESSAGE_LEN;
    use alloc::vec;
    use core::time::Duration;
    use g2g_core::PipelineClock;

    const TAG: u8 = 9;
    const IMU: u16 = 1;
    const ENCODER: u16 = 2;

    struct FixedClock(u64);
    impl PipelineClock for FixedClock {
        fn now_ns(&self) -> u64 {
            self.0
        }
    }

    fn started(now: Duration) -> (SensorSender, Arc<SensorOutbox>) {
        let outbox = Arc::new(SensorOutbox::default());
        let sender = sensor_sender(&outbox);
        let clock = Arc::new(FixedClock(now.as_nanos() as u64));
        outbox.set_clock_sync(ClockSync::new(clock, 0));
        (sender, outbox)
    }

    fn received(receiver: &mut SensorReceiver) -> Vec<(u16, Vec<u8>)> {
        core::iter::from_fn(|| receiver.readings.try_recv().ok())
            .map(|reading| (reading.sensor, reading.bytes))
            .collect()
    }

    #[test]
    fn a_newer_reading_replaces_the_unsent_one_of_its_sensor() {
        let (sender, outbox) = started(Duration::from_secs(10));
        for value in [1u8, 2, 3] {
            sender.send(IMU, Instant::now(), &[value]).unwrap();
        }
        sender.send(ENCODER, Instant::now(), &[7]).unwrap();
        let inbox = Arc::new(SensorInbox::default());
        let mut receiver = sensor_receiver(&inbox);
        inbox.set_timeline_offset(0);
        let mut intake = SensorIntake::new(Some(inbox));
        for tagged in outbox.take_tagged(TAG) {
            assert_eq!(tagged[0], TAG);
            intake.receive(&tagged[1..]).unwrap();
        }
        assert_eq!(
            received(&mut receiver),
            [(IMU, vec![3]), (ENCODER, vec![7])]
        );
        assert!(outbox.take_tagged(TAG).is_empty());
    }

    #[test]
    fn a_reading_that_arrives_after_a_newer_one_is_dropped() {
        let (sender, outbox) = started(Duration::from_secs(10));
        let mut sent = Vec::new();
        for value in [1u8, 2] {
            sender.send(IMU, Instant::now(), &[value]).unwrap();
            sent.extend(outbox.take_tagged(TAG));
        }
        let inbox = Arc::new(SensorInbox::default());
        let mut receiver = sensor_receiver(&inbox);
        inbox.set_timeline_offset(0);
        let mut intake = SensorIntake::new(Some(inbox));
        for tagged in sent.iter().rev() {
            intake.receive(&tagged[1..]).unwrap();
        }
        assert_eq!(received(&mut receiver), [(IMU, vec![2])]);
    }

    #[test]
    fn readings_from_before_the_first_video_frame_are_dropped() {
        let (sender, outbox) = started(Duration::from_secs(10));
        let inbox = Arc::new(SensorInbox::default());
        let mut receiver = sensor_receiver(&inbox);
        let mut intake = SensorIntake::new(Some(inbox.clone()));
        for value in [1u8, 2] {
            sender.send(IMU, Instant::now(), &[value]).unwrap();
            for tagged in outbox.take_tagged(TAG) {
                intake.receive(&tagged[1..]).unwrap();
            }
            inbox.set_timeline_offset(0);
        }
        assert_eq!(received(&mut receiver), [(IMU, vec![2])]);
    }

    #[test]
    fn a_reading_captured_before_the_pipeline_started_is_dropped() {
        let (sender, outbox) = started(Duration::from_secs(1));
        let captured_at = Instant::now().checked_sub(Duration::from_secs(2)).unwrap();
        sender.send(IMU, captured_at, &[1]).unwrap();
        assert!(outbox.take_tagged(TAG).is_empty());
    }

    #[test]
    fn a_slow_reader_loses_the_oldest_readings() {
        let (sender, outbox) = started(Duration::from_secs(10));
        let inbox = Arc::new(SensorInbox::default());
        let mut receiver = sensor_receiver(&inbox);
        inbox.set_timeline_offset(0);
        let mut intake = SensorIntake::new(Some(inbox));
        let sent = KEPT_READINGS as u32 + 10;
        for value in 0..sent {
            sender
                .send(IMU, Instant::now(), &value.to_le_bytes())
                .unwrap();
            for tagged in outbox.take_tagged(TAG) {
                intake.receive(&tagged[1..]).unwrap();
            }
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let first = runtime.block_on(receiver.recv()).unwrap();
        assert_eq!(first.bytes, 10u32.to_le_bytes());
    }

    #[test]
    fn a_short_message_and_a_long_reading_are_rejected() {
        let mut intake = SensorIntake::new(None);
        let (sender, outbox) = started(Duration::from_secs(10));
        sender.send(IMU, Instant::now(), &[]).unwrap();
        let empty_reading = &outbox.take_tagged(TAG)[0][1..];
        assert_eq!(intake.receive(empty_reading), Ok(()));
        assert_eq!(
            intake.receive(&empty_reading[..empty_reading.len() - 1]),
            Err(WireError::Truncated)
        );
        let len = MAX_DATAGRAM_MESSAGE_LEN + 1;
        assert_eq!(
            sender.send(IMU, Instant::now(), &vec![0; len]),
            Err(DatagramMessageTooLong { len })
        );
    }
}
