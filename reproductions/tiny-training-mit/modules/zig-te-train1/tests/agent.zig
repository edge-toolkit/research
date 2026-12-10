const std = @import("std");
const agent = @import("agent");
const host = @import("host.zig");
const expect = std.testing.expect;
const equal = std.testing.expectEqual;

fn response(index: usize, kind: []const u8) !std.json.Parsed(std.json.Value) {
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, try host.response(index), .{});
    errdefer parsed.deinit();
    try std.testing.expectEqualStrings(kind, parsed.value.object.get("type").?.string);
    return parsed;
}

fn run(messages: []const []const u8) !void {
    host.reset(messages);
    try equal(@as(i32, 0), agent.run());
    try equal(@as(usize, 1), host.disconnects);
    try equal(@as(usize, 1), host.connects);
}

test "ready describes the model input and shutdown disconnects" {
    try run(&.{"{\"type\":\"shutdown\"}"});
    const ready = try response(0, "ready");
    defer ready.deinit();
    try equal(@as(i64, 2), ready.value.object.get("input_w").?.integer);
    try equal(@as(i64, 4), ready.value.object.get("input_h").?.integer);
    try equal(@as(i64, 3), ready.value.object.get("input_c").?.integer);
    try equal(@as(i64, 10), ready.value.object.get("classes").?.integer);
    try equal(@as(usize, 1), host.sent);
}

test "response reads reject unsent output after reset and a shorter subsequent run" {
    try run(&.{"{\"type\":\"train\",\"url\":\"image\"}"});
    const previous = try response(1, "error");
    defer previous.deinit();
    try run(&.{"{\"type\":\"shutdown\"}"});
    try std.testing.expectError(error.MissingResponse, host.response(1));
    try std.testing.expectError(error.MissingResponse, host.response(host.responses.len));
    host.reset(&.{});
    try std.testing.expectError(error.MissingResponse, host.response(0));
}

test "delayed connection succeeds within the polling budget" {
    host.reset(&.{"{\"type\":\"shutdown\"}"});
    host.connect_after = 3;
    try equal(@as(i32, 0), agent.run());
    try equal(@as(usize, 3), host.sleeps);
    try equal(@as(usize, 1), host.disconnects);
}

test "connection timeout never announces readiness or invokes inference" {
    host.reset(&.{});
    host.connected = false;
    try equal(@as(i32, -1), agent.run());
    try equal(@as(usize, 200), host.sleeps);
    try equal(@as(usize, 0), host.sent);
    try equal(@as(usize, 0), host.inferences);
}

test "missing agent identity times out without announcing readiness" {
    host.reset(&.{});
    host.identified = false;
    try equal(@as(i32, -1), agent.run());
    try equal(@as(usize, 200), host.sleeps);
    try equal(@as(usize, 0), host.sent);
}

test "disconnect while waiting for messages ends the agent" {
    try run(&.{});
    try equal(@as(usize, 1), host.sent);
    try equal(@as(usize, 200), host.sleeps);
}

test "missing and unknown message types do not prevent the next command" {
    try run(&.{ "{}", "{\"type\":\"other\"}", "{\"type\":\"get_memory\"}" });
    const memory = try response(1, "memory");
    defer memory.deinit();
    try equal(@as(usize, 2), host.sent);
}

test "inference separates the binary decision from the ten-class argmax" {
    try run(&.{"{\"type\":\"infer\",\"url\":\"/storage/image.bin\"}"});
    const result = try response(1, "infer_result");
    defer result.deinit();
    try equal(@as(i64, 0), result.value.object.get("argmax").?.integer);
    try equal(@as(i64, 2), result.value.object.get("full_argmax").?.integer);
    try equal(@as(usize, 10), result.value.object.get("scores").?.array.items.len);
    try equal(@as(i64, -5), result.value.object.get("logits").?.array.items[0].integer);
    try equal(@as(usize, 1), host.inferences);
    try std.testing.expectEqualStrings("/storage/image.bin", host.fetched_url[0..host.fetched_url_length]);
}

test "binary score ties select person" {
    host.reset(&.{"{\"type\":\"infer\",\"url\":\"image\"}"});
    host.scores = @splat(0);
    host.binary = @splat(0);
    try equal(@as(i32, 0), agent.run());
    const result = try response(1, "infer_result");
    defer result.deinit();
    try equal(@as(i64, 1), result.value.object.get("argmax").?.integer);
    try equal(@as(i64, 0), result.value.object.get("full_argmax").?.integer);
}

test "image commands reject missing URLs and short downloads without training" {
    for ([_][]const u8{ "infer", "train", "load_input" }) |kind| {
        var message: [128]u8 = undefined;
        const missing = try std.fmt.bufPrint(&message, "{{\"type\":\"{s}\",\"label\":1}}", .{kind});
        try run(&.{missing});
        var result = try response(1, "error");
        try std.testing.expectEqualStrings("missing url", result.value.object.get("message").?.string);
        result.deinit();
        const short = try std.fmt.bufPrint(&message, "{{\"type\":\"{s}\",\"url\":\"image\",\"label\":1}}", .{kind});
        host.reset(&.{short});
        host.fetched = 1;
        try equal(@as(i32, 0), agent.run());
        result = try response(1, "error");
        defer result.deinit();
        try std.testing.expectEqualStrings("image size mismatch", result.value.object.get("message").?.string);
        try equal(@as(usize, 0), host.inferences);
        try expect(host.trained_label == null);
    }
}

test "training requires an integer label" {
    for ([_][]const u8{
        "{\"type\":\"train\",\"url\":\"image\"}",
        "{\"type\":\"train\",\"url\":\"image\",\"label\":\"person\"}",
    }) |message| {
        try run(&.{message});
        const result = try response(1, "error");
        defer result.deinit();
        try std.testing.expectEqualStrings("missing label", result.value.object.get("message").?.string);
        try expect(host.trained_label == null);
    }
}

test "training forwards the label and reports memory and arena use" {
    try run(&.{"{\"type\":\"train\",\"url\":\"image\",\"label\":1}"});
    const result = try response(1, "train_result");
    defer result.deinit();
    try equal(@as(?c_int, 1), host.trained_label);
    try expect(host.sparse_label == null);
    try equal(@as(?i8, 0x5a), host.canary);
    try equal(@as(i64, 1), result.value.object.get("label").?.integer);
    try equal(@as(i64, 400), result.value.object.get("sram_peak").?.integer);
    try equal(@as(i64, 24), result.value.object.get("arena_touched").?.integer);
}

test "load_input reports the fetched bytes without running inference" {
    try run(&.{"{\"type\":\"load_input\",\"url\":\"image\"}"});
    const result = try response(1, "input_sig");
    defer result.deinit();
    const bytes = result.value.object.get("bytes").?.array.items;
    try equal(@as(usize, 16), bytes.len);
    for (bytes, 0..) |byte, index| try equal(@as(i64, @intCast(index)), byte.integer);
    try equal(@as(usize, 0), host.inferences);
}

test "diagnostics preserve bridge field ordering" {
    try run(&.{
        "{\"type\":\"get_memory\"}",
        "{\"type\":\"get_train_debug\"}",
        "{\"type\":\"get_pooled_sig\"}",
        "{\"type\":\"get_input_sig\"}",
    });
    const memory = try response(1, "memory");
    defer memory.deinit();
    try equal(@as(i64, 800), memory.value.object.get("ft_sur_sram").?.integer);
    const debug = try response(2, "train_debug");
    defer debug.deinit();
    try equal(@as(i64, 1), debug.value.object.get("total_changed").?.integer);
    try equal(@as(i64, 16), debug.value.object.get("snapshot_ready").?.integer);
    try equal(@as(i64, 25), debug.value.object.get("binary_lr_scaled").?.integer);
    const pooled = try response(3, "pooled_sig");
    defer pooled.deinit();
    for (pooled.value.object.get("bytes").?.array.items) |byte| try equal(@as(i64, -7), byte.integer);
    const input = try response(4, "input_sig");
    defer input.deinit();
    for (input.value.object.get("bytes").?.array.items) |byte| try equal(@as(i64, 0), byte.integer);
}

test "reset acknowledges the bridge reset" {
    try run(&.{"{\"type\":\"reset\"}"});
    const result = try response(1, "reset_ack");
    defer result.deinit();
    try equal(@as(usize, 1), host.resets);
}

test "learning rate accepts exponent notation and ignores legacy and invalid values" {
    try run(&.{
        "{\"type\":\"set_lr\",\"binary_lr\":2.5e-1}",
        "{\"type\":\"set_lr\",\"lr\":9,\"blr\":9}",
        "{\"type\":\"set_lr\",\"binary_lr\":\"invalid\"}",
    });
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), host.learning_rate, 0.00001);
    for (1..4) |index| {
        const result = try response(index, "set_lr_ack");
        defer result.deinit();
        try std.testing.expectApproxEqAbs(@as(f64, 0.25), result.value.object.get("binary_lr").?.float, 0.00001);
        try equal(@as(i64, 0), result.value.object.get("lr").?.integer);
    }
}
