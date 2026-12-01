// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::time::Instant;

use bevy::prelude::*;
use bevy_g2g::{VideoPlayer, VideoPlayerPlugins, VideoScreen};
use g2g_player::{LoadOptions, Media, Property, PropertyChange};

const BUNDLED_CLIP: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../g2g-plugins/tests/fixtures/h264_640x480.h264"
);

fn main() {
    let clip = std::env::args()
        .nth(1)
        .unwrap_or_else(|| BUNDLED_CLIP.to_string());
    let clip = std::path::absolute(clip).expect("the working directory exists");
    let uri = format!("file://{}", clip.display());
    App::new()
        .add_plugins(VideoPlayerPlugins::new(uri.clone()).set(WindowPlugin {
            primary_window: Some(Window {
                title: "g2g-player -> Bevy (one wgpu device)".into(),
                resolution: (960, 720).into(),
                ..default()
            }),
            ..default()
        }))
        .insert_resource(Clip(uri))
        .insert_resource(SmokeExit {
            started: Instant::now(),
            exit_after_secs: std::env::var("G2G_EXIT_AFTER_SECS")
                .ok()
                .map(|secs| secs.parse::<f64>().expect("G2G_EXIT_AFTER_SECS is seconds")),
        })
        .add_systems(Startup, setup)
        .add_systems(Update, (spin, loop_at_the_end, smoke_exit))
        .run();
}

#[derive(Component)]
struct Spin;

#[derive(Resource)]
struct Clip(String);

#[derive(Resource)]
struct SmokeExit {
    started: Instant,
    exit_after_secs: Option<f64>,
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(2.0, 1.5, 2.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::WHITE,
            ..default()
        })),
        Transform::from_xyz(0.0, 1.0, 0.0),
        Spin,
        VideoScreen,
    ));
    commands.spawn((
        Mesh3d(meshes.add(Circle::new(4.0))),
        MeshMaterial3d(materials.add(Color::srgb(0.3, 0.3, 0.35))),
        Transform::from_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
    ));
    commands.spawn((
        PointLight {
            intensity: 4_000_000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(4.0, 8.0, 4.0),
    ));
    commands.spawn((
        Camera3d::default(),
        // keeps the video readable on the faces turned away from the light
        AmbientLight {
            brightness: 400.0,
            ..default()
        },
        Transform::from_xyz(-2.0, 2.5, 5.0).looking_at(Vec3::new(0.0, 1.0, 0.0), Vec3::Y),
    ));
}

fn spin(time: Res<Time>, mut spinning: Query<&mut Transform, With<Spin>>) {
    for mut transform in &mut spinning {
        transform.rotate_y(time.delta_secs() * 0.8);
    }
}

// a raw H.264 stream cannot seek, so the clip loops by loading it again
fn loop_at_the_end(player: Res<VideoPlayer>, clip: Res<Clip>) {
    if player.property(Property::EofReached) != PropertyChange::EofReached(true) {
        return;
    }
    // the player pauses at the end and keeps that pause for the next load
    let playing = LoadOptions {
        pause: Some(false),
        ..LoadOptions::default()
    };
    if let Err(error) = player.load(Media::Uri(&clip.0), playing) {
        error!("cannot loop the clip: {error}");
    }
}

fn smoke_exit(smoke: Res<SmokeExit>, player: Res<VideoPlayer>, mut exit: MessageWriter<AppExit>) {
    let Some(secs) = smoke.exit_after_secs else {
        return;
    };
    if smoke.started.elapsed().as_secs_f64() < secs {
        return;
    }
    let frames_drawn = player.frames_drawn();
    if frames_drawn == 0 {
        error!("smoke exit: no video frame was drawn");
        exit.write(AppExit::error());
        return;
    }
    info!("smoke exit: {frames_drawn} video frames drawn");
    exit.write(AppExit::Success);
}
