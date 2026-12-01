// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use bevy::app::PluginGroupBuilder;
use bevy::prelude::*;
use bevy::render::render_asset::RenderAssets;
use bevy::render::renderer::{
    RenderAdapter, RenderAdapterInfo, RenderDevice, RenderInstance, RenderQueue,
};
use bevy::render::settings::RenderCreation;
use bevy::render::texture::GpuImage;
use bevy::render::{Render, RenderApp, RenderPlugin, RenderSystems};

use g2g_player::{LoadOptions, Media, Player, WgpuRenderContext};
use g2g_plugins::gpu::GpuContext;

const SCREEN_WIDTH: u32 = 1920;
const SCREEN_HEIGHT: u32 = 1080;

#[derive(Debug)]
pub struct VideoPlayerPlugins {
    uri: String,
}

impl VideoPlayerPlugins {
    pub fn new(uri: impl Into<String>) -> Self {
        Self { uri: uri.into() }
    }
}

impl PluginGroup for VideoPlayerPlugins {
    fn build(self) -> PluginGroupBuilder {
        let (player, render_creation, cpu_decode_reason) = match Player::with_gpu_decode() {
            Ok((player, context)) => (player, render_creation_on(context), None),
            Err(error) => (
                Player::new(),
                RenderCreation::default(),
                Some(format!("{error:?}")),
            ),
        };
        DefaultPlugins
            .build()
            .set(RenderPlugin {
                render_creation,
                ..default()
            })
            .add(VideoPlayerPlugin {
                player: Arc::new(player),
                uri: self.uri,
                cpu_decode_reason,
            })
    }
}

fn render_creation_on(context: GpuContext) -> RenderCreation {
    RenderCreation::manual(
        RenderDevice::from(context.device),
        RenderQueue::new(context.queue),
        RenderAdapterInfo::new(context.adapter.get_info()),
        RenderAdapter::new(context.adapter),
        RenderInstance::new(context.instance),
    )
}

#[derive(Component, Debug)]
pub struct VideoScreen;

#[derive(Resource, Debug, Clone)]
pub struct VideoPlayer {
    player: Arc<Player>,
    frames_drawn: Arc<AtomicU64>,
}

impl VideoPlayer {
    pub fn frames_drawn(&self) -> u64 {
        self.frames_drawn.load(Ordering::Relaxed)
    }
}

impl Deref for VideoPlayer {
    type Target = Player;

    fn deref(&self) -> &Player {
        &self.player
    }
}

#[derive(Debug)]
struct VideoPlayerPlugin {
    player: Arc<Player>,
    uri: String,
    cpu_decode_reason: Option<String>,
}

#[derive(Resource, Debug, Clone)]
struct VideoScreenImage(Handle<Image>);

#[derive(Resource)]
struct VideoRender {
    context: WgpuRenderContext,
    screen: AssetId<Image>,
    player: VideoPlayer,
}

impl Plugin for VideoPlayerPlugin {
    fn build(&self, app: &mut App) {
        match &self.cpu_decode_reason {
            None => info!("decoding on the GPU with Vulkan Video"),
            Some(reason) => warn!("no Vulkan Video decoder ({reason}), decoding on the CPU"),
        }
        let screen =
            app.world_mut()
                .resource_mut::<Assets<Image>>()
                .add(Image::new_target_texture(
                    SCREEN_WIDTH,
                    SCREEN_HEIGHT,
                    wgpu::TextureFormat::Rgba8UnormSrgb,
                    None,
                ));
        if let Err(error) = self
            .player
            .load(Media::Uri(&self.uri), LoadOptions::default())
        {
            error!("cannot load {}: {error}", self.uri);
        }
        app.insert_resource(VideoPlayer {
            player: self.player.clone(),
            frames_drawn: Arc::default(),
        })
        .insert_resource(VideoScreenImage(screen))
        .add_systems(Update, show_on_new_screens);
    }

    fn finish(&self, app: &mut App) {
        let device = app.world().resource::<RenderDevice>().wgpu_device().clone();
        let queue = (**app.world().resource::<RenderQueue>()).clone();
        let adapter = (**app.world().resource::<RenderAdapter>()).clone();
        // bevy keeps the instance in the render world only
        let instance = (**app.sub_app(RenderApp).world().resource::<RenderInstance>()).clone();
        let context = GpuContext::from_wgpu(instance, adapter, device, queue);
        let player = app.world().resource::<VideoPlayer>().clone();
        let screen = app.world().resource::<VideoScreenImage>().0.id();
        app.sub_app_mut(RenderApp)
            .insert_resource(VideoRender {
                context: WgpuRenderContext::new(&player, context),
                screen,
                player,
            })
            .add_systems(
                Render,
                draw_video
                    .after(RenderSystems::PrepareAssets)
                    .before(RenderSystems::Render),
            );
    }
}

fn show_on_new_screens(
    screen: Res<VideoScreenImage>,
    screens: Query<&MeshMaterial3d<StandardMaterial>, Added<VideoScreen>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    for material in &screens {
        if let Some(mut material) = materials.get_mut(&material.0) {
            material.base_color_texture = Some(screen.0.clone());
        }
    }
}

fn draw_video(mut render: ResMut<VideoRender>, images: Res<RenderAssets<GpuImage>>) {
    if !render.player.wants_redraw() {
        return;
    }
    let Some(screen) = images.get(render.screen) else {
        return;
    };
    if let Err(error) = render.context.render(&screen.texture) {
        error!("cannot draw the video frame: {error:?}");
        return;
    }
    render.player.frames_drawn.fetch_add(1, Ordering::Relaxed);
}
