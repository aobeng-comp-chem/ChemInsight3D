"""Write rendered frames as an animated GIF (Pillow) or an MP4 video (ffmpeg).

Frames are RGB or RGBA uint8 arrays of one size; an alpha channel is
composited onto the background colour first, since neither format here keeps
transparency well. Each frame stays on screen for seconds_per_frame.

MP4 uses the ffmpeg binary shipped with the imageio-ffmpeg package; when it
is not installed, mp4_available() is False and only GIF can be written.
H.264 with yuv420p (what every player accepts) needs even dimensions, so
frames are padded by one pixel where needed. Slow animations are written at
a steady VIDEO_FPS with repeated frames, since some players mishandle
frame rates below 1 fps.
"""
import numpy as np
from PIL import Image

FORMATS = ("mp4", "gif")
VIDEO_FPS = 10


def mp4_available():
    try:
        import imageio_ffmpeg
        imageio_ffmpeg.get_ffmpeg_exe()
        return True
    except Exception:
        return False


def _rgb(frame, background=(255, 255, 255)):
    """An HxWx3 uint8 array; RGBA is composited onto background."""
    a = np.asarray(frame)
    if a.dtype != np.uint8:
        raise ValueError(f"frames must be uint8, got {a.dtype}")
    if a.ndim != 3 or a.shape[2] not in (3, 4):
        raise ValueError(f"frames must be HxWx3 or HxWx4, got {a.shape}")
    if a.shape[2] == 3:
        return a
    alpha = a[..., 3:4].astype(np.float32) / 255.0
    bg = np.asarray(background, dtype=np.float32)
    return (a[..., :3] * alpha + bg * (1.0 - alpha) + 0.5).astype(np.uint8)


def _even(frame):
    """Pad to even width and height by repeating the last row/column."""
    h, w = frame.shape[:2]
    return np.pad(frame, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")


def write_gif(frames, path, seconds_per_frame=1.0, loop=0, background=(255, 255, 255)):
    """Animated GIF; loop=0 repeats forever. Returns the number of frames written."""
    images = [Image.fromarray(_rgb(f, background)) for f in frames]
    if not images:
        raise ValueError("no frames to write")
    duration = max(20, int(round(1000 * seconds_per_frame)))   # GIF delays are in 10 ms steps
    images[0].save(path, format="GIF", save_all=True, append_images=images[1:],
                   duration=duration, loop=loop, optimize=False, disposal=1)
    return len(images)


def write_mp4(frames, path, seconds_per_frame=1.0, background=(255, 255, 255), quality=8):
    """H.264 MP4 via imageio-ffmpeg. Returns the number of animation frames written."""
    import imageio_ffmpeg

    repeats = max(1, int(round(seconds_per_frame * VIDEO_FPS)))
    writer = None
    count = 0
    try:
        for frame in frames:
            rgb = np.ascontiguousarray(_even(_rgb(frame, background)))
            if writer is None:
                size = (rgb.shape[1], rgb.shape[0])
                writer = imageio_ffmpeg.write_frames(
                    path, size, fps=VIDEO_FPS, codec="libx264", quality=quality,
                    pix_fmt_out="yuv420p", macro_block_size=1)
                writer.send(None)                      # start ffmpeg
            elif (rgb.shape[1], rgb.shape[0]) != size:
                raise ValueError("all frames must have the same size")
            for _ in range(repeats):
                writer.send(rgb)
            count += 1
    finally:
        if writer is not None:
            writer.close()
    if count == 0:
        raise ValueError("no frames to write")
    return count


def write_animation(frames, path, fmt=None, seconds_per_frame=1.0, background=(255, 255, 255)):
    """Write frames as 'mp4' or 'gif' (default: from the file extension)."""
    fmt = (fmt or path.rsplit(".", 1)[-1]).lower()
    if fmt == "gif":
        return write_gif(frames, path, seconds_per_frame, background=background)
    if fmt == "mp4":
        if not mp4_available():
            raise RuntimeError("MP4 export needs the imageio-ffmpeg package "
                               "(pip install imageio-ffmpeg); GIF works without it.")
        return write_mp4(frames, path, seconds_per_frame, background=background)
    raise ValueError(f"Unknown animation format {fmt!r}; expected one of {FORMATS}.")
