/*
 * Release links of `ka` discard the `.eh_frame` unwind tables (build.rs
 * passes this script to the linker for the `ka` binary alone).
 *
 * `[profile.release]` sets `panic = "abort"`, so nothing ever unwinds:
 * the tables only serve `RUST_BACKTRACE` frames. rustc emits them even
 * under `panic = "abort"` (since 1.92), and `-C force-unwind-tables=no`
 * cannot remove them from an LTO build — the merged module inherits the
 * pre-compiled std `uwtable` module flag — so the linker drops them
 * (~1 MiB of the shipped binary).
 *
 * crtbegin/crtend keep their own (empty) `.eh_frame`: rustc's
 * self-contained `__do_global_dtors_aux` walks the
 * `__EH_FRAME_BEGIN__`..`__FRAME_END__` range they delimit.
 *
 * INSERT augments the default linker script, so every other section —
 * PT_GNU_RELRO included — keeps its usual layout.
 */
SECTIONS {
  /DISCARD/ : { *(EXCLUDE_FILE(*crtbegin*.o *crtend*.o) .eh_frame) }
}
INSERT AFTER .text;
