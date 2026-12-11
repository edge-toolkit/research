//! Deterministic browser and TinyEngine boundary doubles for the native agent tests.
const std = @import("std");

pub var messages: []const []const u8 = &.{};
pub var cursor: usize = 0;
pub var responses: [64][2048]u8 = undefined;
pub var lengths: [64]usize = undefined;
pub var sent: usize = 0;
pub var connected: bool = true;
pub var identified: bool = true;
pub var connection_polls: usize = 0;
pub var connect_after: usize = 0;
pub var connects: usize = 0;
pub var sleeps: usize = 0;
pub var disconnects: usize = 0;
pub var inferences: usize = 0;
pub var resets: usize = 0;
pub var trained_label: ?c_int = null;
pub var sparse_label: ?c_int = null;
pub var canary: ?i8 = null;
pub var fetched: usize = 24;
pub var fetched_url: [512]u8 = undefined;
pub var fetched_url_length: usize = 0;
pub var input: [24]i8 = undefined;
pub var scores: [10]i32 = undefined;
pub var binary: [10]i32 = undefined;
pub var learning_rate: f32 = 0.1;

pub fn reset(queue: []const []const u8) void {
    messages = queue;
    cursor = 0;
    sent = 0;
    connected = true;
    identified = true;
    connection_polls = 0;
    connect_after = 0;
    connects = 0;
    sleeps = 0;
    disconnects = 0;
    inferences = 0;
    resets = 0;
    trained_label = null;
    sparse_label = null;
    canary = null;
    fetched = input.len;
    fetched_url_length = 0;
    input = @splat(0);
    scores = .{ 10, 20, 50, 0, 0, 0, 0, 0, 0, 0 };
    binary = .{ 15, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    learning_rate = 0.1;
}

pub fn response(index: usize) error{MissingResponse}![]const u8 {
    if (index >= sent) return error.MissingResponse;
    return responses[index][0..lengths[index]];
}

fn write(buffer: [*]u8, max: usize, value: []const u8) usize {
    const length = @min(max, value.len);
    @memcpy(buffer[0..length], value[0..length]);
    return length;
}

export fn js_log(_: [*]const u8, _: usize) void {}
export fn js_set_status(_: [*]const u8, _: usize) void {}
export fn js_ws_connect(_: [*]const u8, _: usize) void {
    connects += 1;
}
export fn js_ws_send(ptr: [*]const u8, len: usize) void {
    std.debug.assert(sent < responses.len and len <= responses[0].len);
    @memcpy(responses[sent][0..len], ptr[0..len]);
    lengths[sent] = len;
    sent += 1;
}
export fn js_ws_disconnect() void {
    disconnects += 1;
}
export fn js_ws_get_state(buffer: [*]u8, max: usize) usize {
    connection_polls += 1;
    const ready = connects > 0 and connected and connection_polls > connect_after and
        (cursor < messages.len or sent == 0);
    return write(buffer, max, if (ready) "connected" else "disconnected");
}
export fn js_ws_get_agent_id(buffer: [*]u8, max: usize) usize {
    return if (identified) write(buffer, max, "test-agent") else 0;
}
export fn js_ws_pop_response(buffer: [*]u8, max: usize) usize {
    if (cursor == messages.len) return 0;
    const message = messages[cursor];
    cursor += 1;
    return write(buffer, max, message);
}
export fn js_get_file_bin(url: [*]const u8, length: usize, buffer: [*]u8, max: usize) usize {
    fetched_url_length = write(&fetched_url, fetched_url.len, url[0..length]);
    for (buffer[0..@min(fetched, max)], 0..) |*byte, index| byte.* = @intCast(index);
    return fetched;
}
export fn js_put_file(_: [*]const u8, _: usize, _: [*]const u8, _: usize) void {}
export fn js_sleep_ms(_: u32) void {
    sleeps += 1;
}
export fn js_get_ws_url(buffer: [*]u8, max: usize) usize {
    return write(buffer, max, "ws://test-hub/ws");
}

export fn te_init() c_int {
    return 0;
}
export fn te_input_width() c_int {
    return 2;
}
export fn te_input_height() c_int {
    return 4;
}
export fn te_input_channels() c_int {
    return 3;
}
export fn te_num_classes() c_int {
    return 10;
}
export fn te_input_size() c_int {
    return input.len;
}
export fn te_input_ptr() [*]i8 {
    return &input;
}
export fn te_run_inference() void {
    inferences += 1;
}
export fn te_get_logits(out: [*]i8) void {
    @memcpy(out[0..10], &[_]i8{ -5, -4, -3, -2, -1, 0, 1, 2, 3, 4 });
}
export fn te_get_scores(out: [*]i32) void {
    @memcpy(out[0..10], &scores);
}
export fn te_get_binary_scores(out: [*]i32) void {
    @memcpy(out[0..10], &binary);
}
export fn te_train_step(label: c_int) void {
    sparse_label = label;
}
export fn te_train_binary_step(label: c_int) void {
    trained_label = label;
}
export fn te_get_train_debug(out: [*]i32) void {
    for (out[0..16], 0..) |*value, index| value.* = @intCast(index + 1);
}
export fn te_get_binary_debug(out: [*]i32) void {
    for (out[0..5], 0..) |*value, index| value.* = @intCast(index + 21);
}
export fn te_get_input_sig(out: [*]i8, n: c_int) void {
    const length: usize = @intCast(n);
    @memcpy(out[0..length], input[0..length]);
}
export fn te_get_pooled_sig(out: [*]i8, n: c_int) void {
    for (out[0..@intCast(n)]) |*value| value.* = -7;
}
export fn te_get_memory(out: [*]i32) void {
    @memcpy(out[0..8], &[_]i32{ 100, 200, 300, 400, 24, 600, 700, 800 });
}
export fn te_arena_fill_canary(value: i8) void {
    canary = value;
}
export fn te_arena_count_touched(_: i8) c_int {
    return 24;
}
export fn te_reset_weights() void {
    resets += 1;
}
export fn te_set_binary_lr(value: f32) void {
    learning_rate = value;
}
export fn te_get_binary_lr() f32 {
    return learning_rate;
}
