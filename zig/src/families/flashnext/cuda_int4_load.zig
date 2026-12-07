//! The int4 tensors packed at load for fn_int4.cu: routed experts and the lm_head (zig/src/cuda/int4.zig).
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const int4 = cuda.int4;

/// Routed pairs a call needs to take the prompt forms: a prompt chunk's rows reach the experts whole, so its
/// routed pairs are the chunk's (the 3,072-row default and every wider one); a decode round's are its streams.
pub const prompt_pairs: usize = 2048;

/// One layer's packed routed experts and the buffers behind them.
pub const Owned = struct {
    up: cuda.DeviceBuffer,
    up_s: cuda.DeviceBuffer,
    down: cuda.DeviceBuffer,
    down_s: cuda.DeviceBuffer,
    ex: int4.Experts,

    pub fn free(self: *Owned) void {
        self.up.free();
        self.up_s.free();
        self.down.free();
        self.down_s.free();
        self.* = undefined;
    }
};

/// Whether the checkpoint's lm_head is GPTQ int4 (a qweight beside no plain weight).
pub fn headIsInt4(store: *wt.Store) bool {
    return store.has("language_model.lm_head.qweight");
}

/// Whether `prefix`'s routed experts are GPTQ int4: the first expert's gate has a qweight.
pub fn isInt4(store: *wt.Store, prefix: []const u8) bool {
    var buf: [256]u8 = undefined;
    return store.has(std.fmt.bufPrint(&buf, "{s}.experts.0.gate_proj.qweight", .{prefix}) catch return false);
}

/// `name`'s qweight int32 [k/8, n] and scales fp16 [k/128, n], its qzeros checked symmetric (borrowed until release).
fn source(store: *wt.Store, name: []const u8, n: usize, k: usize) !int4.Source {
    var buf: [256]u8 = undefined;
    const qw = try store.get(try std.fmt.bufPrint(&buf, "{s}.qweight", .{name}));
    if (!qw.is(.i32, &.{ k / 8, n })) return error.UnexpectedTensor;
    const sc = try store.get(try std.fmt.bufPrint(&buf, "{s}.scales", .{name}));
    if (!sc.is(.f16, &.{ k / int4.checkpoint_group, n })) return error.UnexpectedTensor;
    const qz = try store.get(try std.fmt.bufPrint(&buf, "{s}.qzeros", .{name}));
    if (!qz.is(.i32, &.{ k / int4.checkpoint_group, n / 8 })) return error.UnexpectedTensor;
    if (!int4.zerosAreSymmetric(qz.bytes)) {
        std.log.err("{s}: zero points other than 8 (AutoGPTQ v1 qzeros 7); the engine reads symmetric GPTQ", .{name});
        return error.UnsupportedQuantization;
    }
    return .{ .qweight = qw.bytes, .scales = sc.bytes, .n_full = n, .k_full = k };
}

/// Every routed expert of `prefix` whole, gate and up rows [E][2], down [E], groups of 128, one expert at a time.
pub fn experts(a: std.mem.Allocator, d: *const cuda.Driver, store: *wt.Store, prefix: []const u8) !Owned {
    const e = wt.experts_n;
    const dims = wt.dims;
    const width = wt.moe_w;
    const uw = int4.wordsOf(width, dims);
    const us = int4.scalesOf(width, dims);
    const dw = int4.wordsOf(dims, width);
    const ds = int4.scalesOf(dims, width);
    var up = try cuda.DeviceBuffer.alloc(d, e * 2 * uw * 4);
    errdefer up.free();
    var up_s = try cuda.DeviceBuffer.alloc(d, e * 2 * us * 2);
    errdefer up_s.free();
    var down = try cuda.DeviceBuffer.alloc(d, e * dw * 4);
    errdefer down.free();
    var down_s = try cuda.DeviceBuffer.alloc(d, e * ds * 2);
    errdefer down_s.free();
    const hw = try a.alloc(u32, 2 * uw);
    defer a.free(hw);
    const hs = try a.alloc(u16, 2 * us);
    defer a.free(hs);
    const hdw = try a.alloc(u32, dw);
    defer a.free(hdw);
    const hds = try a.alloc(u16, ds);
    defer a.free(hds);
    var buf: [256]u8 = undefined;
    for (0..e) |x| {
        defer store.release();
        for ([_][]const u8{ "gate_proj", "up_proj" }, 0..) |proj, m| {
            const src = try source(store, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.{s}", .{ prefix, x, proj }), width, dims);
            const sl: int4.Slice = .{ .n0 = 0, .n = width, .k0 = 0, .k = dims, .gs = int4.checkpoint_group };
            try int4.packWords(src, sl, hw[m * uw ..][0..uw]);
            try int4.packScales(src, sl, hs[m * us ..][0..us]);
        }
        const src = try source(store, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.down_proj", .{ prefix, x }), dims, width);
        const sl: int4.Slice = .{ .n0 = 0, .n = dims, .k0 = 0, .k = width, .gs = int4.checkpoint_group };
        try int4.packWords(src, sl, hdw);
        try int4.packScales(src, sl, hds);
        try up.upload(x * 2 * uw * 4, std.mem.sliceAsBytes(hw));
        try up_s.upload(x * 2 * us * 2, std.mem.sliceAsBytes(hs));
        try down.upload(x * dw * 4, std.mem.sliceAsBytes(hdw));
        try down_s.upload(x * ds * 2, std.mem.sliceAsBytes(hds));
    }
    const ex: int4.Experts = .{ .up = up.ptr, .up_s = up_s.ptr, .down = down.ptr, .down_s = down_s.ptr, .width = @intCast(width), .dims = @intCast(dims) };
    return .{ .up = up, .up_s = up_s, .down = down, .down_s = down_s, .ex = ex };
}

/// The lm_head packed as one int4 matrix [vocab, dims]: words in `w`, scales in `s` of the returned projection.
pub fn head(a: std.mem.Allocator, d: *const cuda.Driver, store: *wt.Store) !wt.Q4 {
    defer store.release();
    const src = try source(store, "language_model.lm_head", wt.vocab, wt.dims);
    const sl: int4.Slice = .{ .n0 = 0, .n = src.n_full, .k0 = 0, .k = src.k_full, .gs = int4.checkpoint_group };
    const words = try a.alloc(u32, int4.wordsOf(sl.n, sl.k));
    defer a.free(words);
    try int4.packWords(src, sl, words);
    const scales = try a.alloc(u16, int4.scalesOf(sl.n, sl.k));
    defer a.free(scales);
    try int4.packScales(src, sl, scales);
    const wb = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(words));
    errdefer wb.free();
    const sb = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(scales));
    var p = wt.Q4.empty(d);
    p.w = wb;
    p.s = sb;
    p.n = wt.vocab;
    p.k = wt.dims;
    p.int4 = .{ .w = wb.ptr, .s = sb.ptr, .n = @intCast(sl.n), .k = @intCast(sl.k) };
    return p;
}

/// The lm_head's rows at `ids` dequantized to BF16 ((q - 8) * scale rounded): the draft head's source (drafts only).
pub fn headRows(a: std.mem.Allocator, store: *wt.Store, ids: []const u32) ![]u8 {
    defer store.release();
    const src = try source(store, "language_model.lm_head", wt.vocab, wt.dims);
    const out = try a.alloc(u8, ids.len * wt.dims * 2);
    errdefer a.free(out);
    for (ids, 0..) |id, r| for (0..wt.dims) |k| {
        const v: f32 = int4.weight(src, id, k);
        const bits: u32 = @bitCast(v);
        // round to nearest even into bf16
        const rounded: u32 = bits +% (0x7FFF + ((bits >> 16) & 1));
        std.mem.writeInt(u16, out[(r * wt.dims + k) * 2 ..][0..2], @intCast(rounded >> 16), .little);
    };
    return out;
}

