// Fixed-work decode benchmark: decode an embedded PNG or JPEG N times.
const std = @import("std");
const zigimg = @import("zigimg");

const png_bytes = @embedFile("photo.png");
const jpg_bytes = @embedFile("photo.jpg");

pub fn main(init: std.process.Init) !void {
    const allocator = std.heap.smp_allocator;
    var args = try init.minimal.args.iterateAllocator(allocator);
    defer args.deinit();
    _ = args.next();
    const format = args.next() orelse "png";
    const iterations = try std.fmt.parseInt(usize, args.next() orelse "10", 10);
    const bytes: []const u8 = if (std.mem.eql(u8, format, "jpg")) jpg_bytes else png_bytes;
    var checksum: u64 = 0;
    for (0..iterations) |_| {
        var image = try zigimg.Image.fromMemory(allocator, bytes);
        defer image.deinit(allocator);
        const raw = image.rawBytes();
        checksum +%= raw[raw.len / 2] +% raw[raw.len - 1] +% image.width;
    }
    std.debug.print("{d}\n", .{checksum});
}
