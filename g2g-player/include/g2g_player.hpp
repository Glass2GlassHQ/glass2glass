// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#ifndef G2G_PLAYER_HPP
#define G2G_PLAYER_HPP

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "g2g_player.h"

namespace g2g {

class PlayerError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

enum class PlayerProperty : uint32_t {
  Pause = G2G_PLAYER_PAUSE,
  Position = G2G_PLAYER_POSITION,
  Duration = G2G_PLAYER_DURATION,
  EofReached = G2G_PLAYER_EOF_REACHED,
};

enum class PlayerEventKind : uint32_t {
  FileLoaded = G2G_PLAYER_FILE_LOADED,
  EndFile = G2G_PLAYER_END_FILE,
  Seek = G2G_PLAYER_SEEK,
  PlaybackRestart = G2G_PLAYER_PLAYBACK_RESTART,
  PropertyChange = G2G_PLAYER_PROPERTY_CHANGE,
  VideoReconfig = G2G_PLAYER_VIDEO_RECONFIG,
};

struct PlayerEvent {
  PlayerEventKind kind;
  uint32_t detail;
  std::optional<uint64_t> value;
  std::string text;
};

struct PlayerLoadOptions {
  std::optional<std::chrono::nanoseconds> start;
  std::optional<bool> paused;
};

namespace player_detail {

inline uint64_t nanos(std::chrono::nanoseconds time) {
  if (time.count() < 0) {
    throw PlayerError("player time must be nonnegative");
  }
  return static_cast<uint64_t>(time.count());
}

inline void check(int32_t status, char *message = nullptr) {
  std::unique_ptr<char, decltype(&g2g_player_error_free)> owned(
      message, g2g_player_error_free);
  if (status != G2G_PLAYER_OK) {
    throw PlayerError(message ? message : "player call failed");
  }
}

inline std::optional<uint64_t> scalar(const G2gPlayerValue &value) {
  if (value.present) {
    return value.value;
  }
  return std::nullopt;
}

} // namespace player_detail

class PlayerGl;

class Player {
public:
  Player() : handle_(create(), g2g_player_free) {}

  void load_uri(const std::string &uri, const PlayerLoadOptions &options = {}) {
    load(G2G_PLAYER_URI, uri, options);
  }

  void load_launch(const std::string &line,
                   const PlayerLoadOptions &options = {}) {
    load(G2G_PLAYER_LAUNCH_LINE, line, options);
  }

  void set_discard_audio(bool discard) {
    player_detail::check(g2g_player_set_discard_audio(handle_.get(), discard));
  }

  void play() { player_detail::check(g2g_player_set_paused(handle_.get(), 0)); }
  void pause() {
    player_detail::check(g2g_player_set_paused(handle_.get(), 1));
  }
  void stop() { player_detail::check(g2g_player_stop(handle_.get())); }

  void seek(std::chrono::nanoseconds position) {
    char *error = nullptr;
    auto status =
        g2g_player_seek(handle_.get(), player_detail::nanos(position), &error);
    player_detail::check(status, error);
  }

  std::optional<uint64_t> property(PlayerProperty property) const {
    G2gPlayerValue value{};
    player_detail::check(g2g_player_get_property(
        handle_.get(), static_cast<uint32_t>(property), &value));
    return player_detail::scalar(value);
  }

  void observe(PlayerProperty property) {
    player_detail::check(
        g2g_player_observe(handle_.get(), static_cast<uint32_t>(property)));
  }

  std::optional<PlayerEvent> wait_event(std::chrono::nanoseconds timeout = {}) {
    G2gPlayerEvent event{};
    auto status = g2g_player_wait_event(handle_.get(),
                                        player_detail::nanos(timeout), &event);
    if (status == 0) {
      return std::nullopt;
    }
    if (status < 0) {
      player_detail::check(status);
    }
    return PlayerEvent{static_cast<PlayerEventKind>(event.kind), event.detail,
                       player_detail::scalar(event.property),
                       event.text ? event.text : ""};
  }

  bool wants_redraw() const {
    return g2g_player_wants_redraw(handle_.get()) != 0;
  }

  /* Runs on a playback thread whenever a new picture is ready. It must not
   * throw. */
  void set_update_callback(std::function<void()> update) {
    // g2g_player.h requires a replaced callback to stay usable until player free
    update_callbacks_.push_back(
        std::make_unique<std::function<void()>>(std::move(update)));
    player_detail::check(g2g_player_set_update_callback(
        handle_.get(), &Player::call_update, update_callbacks_.back().get()));
  }

private:
  friend class PlayerGl;

  static void call_update(void *user) noexcept {
    (*static_cast<std::function<void()> *>(user))();
  }

  static G2gPlayer *create() {
    if (g2g_player_abi_version() != G2G_PLAYER_ABI_VERSION) {
      throw PlayerError("incompatible g2g player ABI version");
    }
    return g2g_player_new();
  }

  void load(uint32_t kind, const std::string &source,
            const PlayerLoadOptions &options) {
    if (source.find('\0') != std::string::npos) {
      throw PlayerError("player source contains an embedded NUL");
    }
    G2gPlayerLoadOptions args{
        options.start ? player_detail::nanos(*options.start) : 0,
        options.start ? 1u : 0u,
        options.paused ? static_cast<int32_t>(*options.paused) : -1,
    };
    char *error = nullptr;
    auto status =
        g2g_player_load(handle_.get(), kind, source.c_str(), &args, &error);
    player_detail::check(status, error);
  }

  // C++ destroys members in reverse declaration order
  std::vector<std::unique_ptr<std::function<void()>>> update_callbacks_;
  std::unique_ptr<G2gPlayer, decltype(&g2g_player_free)> handle_;
};

/* Keep the original GL context current during creation, rendering and resource
 * release. Call close() before switching away if the renderer outlives it. */
class PlayerGl {
public:
  PlayerGl(const Player &player, G2gPlayerGlGetProc get_proc,
           void *user = nullptr)
      : handle_(g2g_player_gl_new(player.handle_.get(), get_proc, user),
                g2g_player_gl_free) {
    if (!handle_) {
      throw PlayerError("could not create a player GL renderer");
    }
  }

  void render(const G2gPlayerGlTarget &target) {
    char *error = nullptr;
    auto status = g2g_player_gl_render(handle_.get(), &target, &error);
    player_detail::check(status, error);
  }

  void close() { handle_.reset(); }

private:
  std::unique_ptr<G2gPlayerGl, decltype(&g2g_player_gl_free)> handle_;
};

} // namespace g2g

#endif
