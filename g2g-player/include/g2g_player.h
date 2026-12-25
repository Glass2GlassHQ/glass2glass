// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#ifndef G2G_PLAYER_H
#define G2G_PLAYER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define G2G_PLAYER_ABI_VERSION 1u

/* Link against the g2g_player shared library. Playback runs on a worker thread.
 * Any thread can call into a player handle, but only one thread at a time
 * waits for events, and player free runs after every other call returns. A GL
 * handle can render separately on the host's GL thread. */
typedef struct G2gPlayer G2gPlayer;
typedef struct G2gPlayerGl G2gPlayerGl;

enum {
  G2G_PLAYER_OK = 0,
  G2G_PLAYER_INVALID_ARGUMENT = -1,
  G2G_PLAYER_FAILED = -2
};

enum { G2G_PLAYER_URI = 0, G2G_PLAYER_LAUNCH_LINE = 1 };

typedef struct {
  uint64_t start_ns;
  uint32_t has_start; /* 0 or 1 */
  int32_t pause;      /* -1 keeps the current state, 0 plays, 1 pauses */
} G2gPlayerLoadOptions;

enum {
  G2G_PLAYER_PAUSE = 1,
  G2G_PLAYER_POSITION = 2,
  G2G_PLAYER_DURATION = 3,
  G2G_PLAYER_EOF_REACHED = 4
};

/* Position and duration are in nanoseconds. Boolean properties use 0 or 1.
 * `present` is 0 while the value is unavailable. */
typedef struct {
  uint64_t value;
  uint32_t present;
  uint32_t reserved;
} G2gPlayerValue;

enum {
  G2G_PLAYER_FILE_LOADED = 1,
  G2G_PLAYER_END_FILE = 2,
  G2G_PLAYER_SEEK = 3,
  G2G_PLAYER_PLAYBACK_RESTART = 4,
  G2G_PLAYER_PROPERTY_CHANGE = 5,
  G2G_PLAYER_VIDEO_RECONFIG = 6
};

enum {
  G2G_PLAYER_END_EOF = 1,
  G2G_PLAYER_END_STOP = 2,
  G2G_PLAYER_END_ERROR = 3
};

/* `detail` holds the end reason or property ID for those events. `text` is
 * the borrowed UTF-8 message for an error and is valid until the next event
 * poll or player free. Other events carry a null `text`. */
typedef struct {
  uint32_t kind;
  uint32_t detail;
  G2gPlayerValue property;
  const char *text;
} G2gPlayerEvent;

uint32_t g2g_player_abi_version(void);
G2gPlayer *g2g_player_new(void);
void g2g_player_free(G2gPlayer *player);

/* Source is a NUL-terminated UTF-8 string. NULL options use the defaults.
 * A launch line ends in playervideosink. On failure, an optional `error`
 * pointer receives an owned message. On success it receives NULL. */
int32_t g2g_player_load(const G2gPlayer *player, uint32_t kind,
                        const char *source, const G2gPlayerLoadOptions *options,
                        char **error);
void g2g_player_error_free(char *error);
int32_t g2g_player_set_paused(const G2gPlayer *player, uint32_t paused);
int32_t g2g_player_stop(const G2gPlayer *player);
/* Discard is 0 or 1. This sets the audio route for later URI loads. */
int32_t g2g_player_set_discard_audio(const G2gPlayer *player, uint32_t discard);
/* Queues a seek. `error` follows the same ownership contract as for load. */
int32_t g2g_player_seek(const G2gPlayer *player, uint64_t position_ns,
                        char **error);
int32_t g2g_player_get_property(const G2gPlayer *player, uint32_t kind,
                                G2gPlayerValue *out);
int32_t g2g_player_observe(const G2gPlayer *player, uint32_t kind);
/* A zero timeout polls. Returns 1 for an event, 0 for a timeout or -1 for an
 * invalid argument. `out` is written only when the return value is 1. */
int32_t g2g_player_wait_event(const G2gPlayer *player, uint64_t timeout_ns,
                              G2gPlayerEvent *out);
int32_t g2g_player_wants_redraw(const G2gPlayer *player);
/* Runs whenever a picture is ready to draw, on a playback thread or inside a
 * player or render call, so it must only schedule a redraw. The callback and
 * user data must stay usable from any thread until player free, and the
 * callback must never unwind across the ABI. */
typedef void (*G2gPlayerUpdate)(void *user);
int32_t g2g_player_set_update_callback(const G2gPlayer *player,
                                       G2gPlayerUpdate update, void *user);

typedef struct {
  uint32_t framebuffer;
  uint32_t width;
  uint32_t height;
  uint32_t flip_y;           /* 0 or 1 */
  uint32_t bits_per_channel; /* typically 8 or 10, valid range 1 through 63 */
} G2gPlayerGlTarget;

/* The loader and user data must stay usable until renderer free. The callback
 * receives a NUL-terminated name for the duration of the call and must never
 * unwind across the ABI. Keep the original GL context current for creation,
 * drawing and destruction. Serialize calls on each renderer. */
typedef const void *(*G2gPlayerGlGetProc)(void *user, const char *name);
G2gPlayerGl *g2g_player_gl_new(const G2gPlayer *player,
                               G2gPlayerGlGetProc get_proc, void *user);
int32_t g2g_player_gl_render(G2gPlayerGl *context,
                             const G2gPlayerGlTarget *target, char **error);
void g2g_player_gl_free(G2gPlayerGl *context);

#ifdef __cplusplus
}
#endif

#endif
