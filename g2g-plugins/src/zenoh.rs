// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use zenoh::liveliness::LivelinessToken;
use zenoh::{Session, Wait};

use g2g_core::{G2gError, HardwareError, NetworkFailure, PropError, PropValue};

pub(crate) const DEFAULT_MODE: &str = "peer";
pub(crate) const MODE_VALUES: &str = "peer | client";

// rmw_zenoh writes this QoS field for a publisher or subscriber left on ROS 2's defaults
const ROS2_DEFAULT_QOS: &str = "::,10:,:,:,,";
const ROS2_GID_LEN: u8 = 16;
// a ROS 2 node owns the entities it declares, and each element is the only node on its session
const ROS2_NODE_ID: u32 = 0;
const ROS2_ENTITY_ID: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ros2Entity {
    Publisher,
    Subscriber,
}

impl Ros2Entity {
    fn kind(self) -> &'static str {
        match self {
            Ros2Entity::Publisher => "MP",
            Ros2Entity::Subscriber => "MS",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Ros2Topic {
    pub domain: u64,
    pub topic: String,
    pub dds_type: String,
    pub type_hash: String,
    pub node: String,
}

impl Ros2Topic {
    pub(crate) fn data_key_expression(&self) -> String {
        format!(
            "{}/{}/{}/{}",
            self.domain,
            self.topic.trim_start_matches('/'),
            self.dds_type,
            self.type_hash
        )
    }

    pub(crate) fn node_token(&self, zenoh_id: &str) -> String {
        format!(
            "@ros2_lv/{}/{zenoh_id}/{ROS2_NODE_ID}/0/NN/%/%/{}",
            self.domain, self.node
        )
    }

    pub(crate) fn entity_token(&self, zenoh_id: &str, entity: Ros2Entity) -> String {
        // rmw_zenoh replaces each slash of a name inside a liveliness token with a percent sign
        let mangled_topic = self.topic.replace('/', "%");
        format!(
            "@ros2_lv/{}/{zenoh_id}/{ROS2_NODE_ID}/{ROS2_ENTITY_ID}/{}/%/%/{}/{mangled_topic}/{}/{}/{ROS2_DEFAULT_QOS}",
            self.domain,
            entity.kind(),
            self.node,
            self.dds_type,
            self.type_hash
        )
    }
}

// rmw_zenoh_cpp drops a sample whose attachment is missing or shorter than this layout
pub(crate) fn ros2_attachment(sequence: i64, source_timestamp_ns: i64, gid: [u8; 16]) -> Vec<u8> {
    let mut attachment = Vec::with_capacity(8 + 8 + 1 + gid.len());
    attachment.extend_from_slice(&sequence.to_le_bytes());
    attachment.extend_from_slice(&source_timestamp_ns.to_le_bytes());
    attachment.push(ROS2_GID_LEN);
    attachment.extend_from_slice(&gid);
    attachment
}

// `geometry_msgs/msg/Twist` is `geometry_msgs::msg::dds_::Twist_` on the wire
pub(crate) fn ros2_dds_type(ros_type: &str) -> Option<String> {
    let mut parts = ros_type.split('/');
    let (Some(package), Some(kind), Some(name), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return None;
    };
    if package.is_empty() || kind.is_empty() || name.is_empty() {
        return None;
    }
    Some(format!("{package}::{kind}::dds_::{name}_"))
}

pub(crate) fn session_error(_: zenoh::Error) -> G2gError {
    G2gError::Network(NetworkFailure::Stream)
}

#[derive(Debug)]
pub(crate) struct OpenSession {
    pub session: Session,
    pub key_expression: String,
    pub _tokens: Vec<LivelinessToken>,
}

// zenoh panics on a current-thread tokio runtime, which g2g-launch runs, so elements call this from a thread of their own
pub(crate) fn open_session(
    config: zenoh::Config,
    key_expr: &str,
    ros2: Option<&Ros2Topic>,
    entity: Ros2Entity,
) -> Result<OpenSession, G2gError> {
    let session = zenoh::open(config).wait().map_err(session_error)?;
    let Some(topic) = ros2 else {
        return Ok(OpenSession {
            session,
            key_expression: key_expr.to_string(),
            _tokens: Vec::new(),
        });
    };
    let zenoh_id = session.zid().to_string();
    let tokens = [
        topic.node_token(&zenoh_id),
        topic.entity_token(&zenoh_id, entity),
    ]
    .into_iter()
    .map(|token| session.liveliness().declare_token(token).wait())
    .collect::<Result<Vec<_>, _>>()
    .map_err(session_error)?;
    Ok(OpenSession {
        key_expression: topic.data_key_expression(),
        session,
        _tokens: tokens,
    })
}

#[derive(Debug)]
pub(crate) struct ZenohSettings {
    pub mode: String,
    pub connect: String,
    pub listen: String,
    pub key_expr: String,
    pub ros2_type: String,
    pub ros2_type_hash: String,
    pub ros2_domain: u64,
}

impl ZenohSettings {
    pub(crate) fn new() -> Self {
        Self {
            mode: String::from(DEFAULT_MODE),
            connect: String::new(),
            listen: String::new(),
            key_expr: String::new(),
            ros2_type: String::new(),
            ros2_type_hash: String::new(),
            ros2_domain: 0,
        }
    }

    pub(crate) fn config(&self) -> Result<zenoh::Config, G2gError> {
        let mut config = zenoh::Config::default();
        let invalid = |_| G2gError::Hardware(HardwareError::Other);
        config
            .insert_json5("mode", &format!("\"{}\"", self.mode))
            .map_err(invalid)?;
        for (key, endpoints) in [
            ("connect/endpoints", &self.connect),
            ("listen/endpoints", &self.listen),
        ] {
            if endpoints.is_empty() {
                continue;
            }
            let quoted: Vec<String> = endpoints
                .split(',')
                .map(|endpoint| format!("\"{}\"", endpoint.trim()))
                .collect();
            config
                .insert_json5(key, &format!("[{}]", quoted.join(",")))
                .map_err(invalid)?;
        }
        Ok(config)
    }

    pub(crate) fn ros2_topic(&self, node: &str) -> Result<Option<Ros2Topic>, G2gError> {
        if self.ros2_type.is_empty() {
            return Ok(None);
        }
        let dds_type = ros2_dds_type(&self.ros2_type).ok_or(G2gError::NotConfigured)?;
        if self.ros2_type_hash.is_empty() {
            return Err(G2gError::NotConfigured);
        }
        Ok(Some(Ros2Topic {
            domain: self.ros2_domain,
            topic: self.key_expr.clone(),
            dds_type,
            type_hash: self.ros2_type_hash.clone(),
            node: node.to_string(),
        }))
    }

    pub(crate) fn set_property(
        &mut self,
        name: &str,
        value: &PropValue,
    ) -> Option<Result<(), PropError>> {
        let text = || value.as_str().map(str::to_string).ok_or(PropError::Type);
        let result = match name {
            "mode" => text().and_then(|mode| match mode.as_str() {
                "peer" | "client" => {
                    self.mode = mode;
                    Ok(())
                }
                _ => Err(PropError::Value),
            }),
            "connect" => text().map(|endpoints| self.connect = endpoints),
            "listen" => text().map(|endpoints| self.listen = endpoints),
            "key-expr" => text().map(|key_expr| self.key_expr = key_expr),
            "ros2-type" => text().map(|ros_type| self.ros2_type = ros_type),
            "ros2-type-hash" => text().map(|hash| self.ros2_type_hash = hash),
            "ros2-domain" => value
                .as_uint()
                .ok_or(PropError::Type)
                .map(|domain| self.ros2_domain = domain),
            _ => return None,
        };
        Some(result)
    }

    pub(crate) fn get_property(&self, name: &str) -> Option<PropValue> {
        match name {
            "mode" => Some(PropValue::Str(self.mode.clone())),
            "connect" => Some(PropValue::Str(self.connect.clone())),
            "listen" => Some(PropValue::Str(self.listen.clone())),
            "key-expr" => Some(PropValue::Str(self.key_expr.clone())),
            "ros2-type" => Some(PropValue::Str(self.ros2_type.clone())),
            "ros2-type-hash" => Some(PropValue::Str(self.ros2_type_hash.clone())),
            "ros2-domain" => Some(PropValue::Uint(self.ros2_domain)),
            _ => None,
        }
    }
}

macro_rules! zenoh_property_table {
    ($($own:expr),* $(,)?) => {
        &[
            g2g_core::PropertySpec::new("mode", g2g_core::PropKind::Str, "zenoh session mode")
                .with_default($crate::zenoh::DEFAULT_MODE)
                .with_enum_values($crate::zenoh::MODE_VALUES),
            g2g_core::PropertySpec::new(
                "connect",
                g2g_core::PropKind::Str,
                "comma-separated endpoints to connect to, such as tcp/192.168.1.5:7447, multicast scouting when empty",
            )
            .with_default(""),
            g2g_core::PropertySpec::new(
                "listen",
                g2g_core::PropKind::Str,
                "comma-separated endpoints a peer listens on, zenoh's default when empty",
            )
            .with_default(""),
            g2g_core::PropertySpec::new(
                "key-expr",
                g2g_core::PropKind::Str,
                "zenoh key expression, or the ROS 2 topic name when ros2-type is set, required",
            )
            .with_default(""),
            g2g_core::PropertySpec::new(
                "ros2-type",
                g2g_core::PropKind::Str,
                "ROS 2 message type such as geometry_msgs/msg/Twist, empty for plain zenoh",
            )
            .with_default(""),
            g2g_core::PropertySpec::new(
                "ros2-type-hash",
                g2g_core::PropKind::Str,
                "the type's RIHS01_ hash from `ros2 interface`, required with ros2-type",
            )
            .with_default(""),
            g2g_core::PropertySpec::new("ros2-domain", g2g_core::PropKind::Uint, "ROS 2 domain id")
                .with_default("0"),
            $($own),*
        ]
    };
}
pub(crate) use zenoh_property_table;

#[cfg(test)]
mod tests {
    use super::*;

    // captured from `ros2 topic pub /cmd_vel geometry_msgs/msg/Twist` on Jazzy with rmw_zenoh_cpp 0.2.13
    const TWIST_HASH: &str =
        "RIHS01_9c45bf16fe0983d80e3cfe750d6835843d265a9a6c46bd2e609fcddde6fb8d2a";
    const CAPTURED_KEY: &str = "0/cmd_vel/geometry_msgs::msg::dds_::Twist_/RIHS01_9c45bf16fe0983d80e3cfe750d6835843d265a9a6c46bd2e609fcddde6fb8d2a";
    const CAPTURED_ATTACHMENT: &str =
        "09000000000000000921360aacbaee181058bcfcacb67e7da15de82eacd3a1046e";
    const CAPTURED_ZENOH_ID: &str = "61457af4a9dd381d26ef4587e322c62b";
    const CAPTURED_NODE_TOKEN: &str =
        "@ros2_lv/0/61457af4a9dd381d26ef4587e322c62b/0/0/NN/%/%/_ros2cli_370776";
    const CAPTURED_PUBLISHER_TOKEN: &str = "@ros2_lv/0/61457af4a9dd381d26ef4587e322c62b/0/4/MP/%/%/_ros2cli_370776/%cmd_vel/geometry_msgs::msg::dds_::Twist_/RIHS01_9c45bf16fe0983d80e3cfe750d6835843d265a9a6c46bd2e609fcddde6fb8d2a/::,10:,:,:,,";

    fn cmd_vel() -> Ros2Topic {
        Ros2Topic {
            domain: 0,
            topic: String::from("/cmd_vel"),
            dds_type: ros2_dds_type("geometry_msgs/msg/Twist").expect("a ROS 2 type"),
            type_hash: String::from(TWIST_HASH),
            node: String::from("_ros2cli_370776"),
        }
    }

    #[test]
    fn keys_and_tokens_match_what_rmw_zenoh_declares() {
        let topic = cmd_vel();
        assert_eq!(topic.data_key_expression(), CAPTURED_KEY);
        assert_eq!(topic.node_token(CAPTURED_ZENOH_ID), CAPTURED_NODE_TOKEN);
        // ros2cli's publisher was its node's fourth entity, an element's is its first
        assert_eq!(
            topic.entity_token(CAPTURED_ZENOH_ID, Ros2Entity::Publisher),
            CAPTURED_PUBLISHER_TOKEN.replace("/0/4/MP/", "/0/1/MP/")
        );
    }

    #[test]
    fn the_attachment_matches_what_rmw_zenoh_sends() {
        let captured: Vec<u8> = (0..CAPTURED_ATTACHMENT.len())
            .step_by(2)
            .map(|at| u8::from_str_radix(&CAPTURED_ATTACHMENT[at..at + 2], 16).unwrap())
            .collect();
        let sequence = i64::from_le_bytes(captured[..8].try_into().unwrap());
        let timestamp = i64::from_le_bytes(captured[8..16].try_into().unwrap());
        let gid: [u8; 16] = captured[17..].try_into().unwrap();
        assert_eq!(ros2_attachment(sequence, timestamp, gid), captured);
    }

    #[test]
    fn only_a_package_kind_name_type_maps_to_a_dds_name() {
        assert_eq!(
            ros2_dds_type("std_msgs/msg/String").as_deref(),
            Some("std_msgs::msg::dds_::String_")
        );
        assert_eq!(ros2_dds_type("std_msgs/String"), None);
        assert_eq!(ros2_dds_type("a/b/c/d"), None);
    }
}
